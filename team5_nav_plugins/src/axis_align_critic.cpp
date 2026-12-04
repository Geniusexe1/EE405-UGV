// AxisAlignCritic: MPPI critic for mecanum bases.
//
// Each wheel needs |vx| + |vy| + k|wz|, so pure forward/sideways motion reaches the wheel
// limit (0.54 m/s on our JetRover) while 45-degree diagonal motion only gets ~0.38 m/s.
// Forward and sideways are equally fast, so the fastest heading is whichever of the four
// robot axes (+x, -x, +y, -y) is closest to the path direction: never more than 45 deg of turning.
//
// Cost per trajectory = (mean over time of max(0, axis_error - deadband) * weight) ^ power,
// where axis_error in [0, pi/4] is the angle between the trajectory yaw and the nearest axis
// relative to the path direction ahead of the robot. Disabled within threshold_to_consider of
// the goal so GoalAngleCritic controls the final heading.
//
// Only element access is used on the xtensor members (no xtensor expressions), to keep the
// coupling to the installed nav2_mppi_controller build minimal.

#include <algorithm>
#include <cmath>
#include <limits>

#include "angles/angles.h"
#include "nav2_mppi_controller/critic_function.hpp"
#include "nav2_mppi_controller/models/state.hpp"
#include "nav2_mppi_controller/tools/utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/utils.h"

namespace mppi::critics
{

class AxisAlignCritic : public CriticFunction
{
public:
  void initialize() override
  {
    auto getParam = parameters_handler_->getParamGetter(name_);
    getParam(power_, "cost_power", 1);
    getParam(weight_, "cost_weight", 4.0);
    getParam(threshold_to_consider_, "threshold_to_consider", 0.5);
    getParam(lookahead_, "lookahead_dist", 0.6);
    getParam(deadband_, "deadband", 0.05);
    // obstacle within this distance on BOTH sides of the path = narrow gap (0 = off)
    getParam(narrow_half_width_, "narrow_half_width", 0.22);
    getParam(side_penalty_, "side_penalty", 0.6);   // rad-equivalent extra cost for moving sideways
    getParam(back_penalty_, "back_penalty", 0.6);   // ... for moving backward (camera side leading)
    RCLCPP_INFO(
      logger_, "AxisAlignCritic: power %d, weight %.2f, lookahead %.2f m, deadband %.3f rad, "
      "off within %.2f m of goal, narrow gap < %.2f m", power_, weight_, lookahead_, deadband_,
      threshold_to_consider_, 2 * narrow_half_width_);
  }

  void score(CriticData & data) override
  {
    const auto & path = data.path;
    const size_t n = path.x.shape(0);
    if (!enabled_ || n < 2) {
      return;
    }
    const auto & robot = data.state.pose.pose;
    const float rx = robot.position.x, ry = robot.position.y;
    {
      const float gx = path.x(n - 1) - rx, gy = path.y(n - 1) - ry;
      if (gx * gx + gy * gy < threshold_to_consider_ * threshold_to_consider_) {
        return;
      }
    }

    // closest path point to the robot
    size_t closest = 0;
    float best = std::numeric_limits<float>::max();
    for (size_t i = 0; i < n; ++i) {
      const float dx = path.x(i) - rx, dy = path.y(i) - ry;
      const float d = dx * dx + dy * dy;
      if (d < best) {
        best = d;
        closest = i;
      }
    }
    // walk lookahead_ metres along the path
    size_t target = closest;
    float acc = 0.0f;
    while (target + 1 < n && acc < lookahead_) {
      acc += std::hypot(path.x(target + 1) - path.x(target), path.y(target + 1) - path.y(target));
      ++target;
    }
    const float tx = path.x(target) - rx, ty = path.y(target) - ry;
    if (tx * tx + ty * ty < 1e-4f) {
      return;
    }
    const double ref = std::atan2(ty, tx);

    // Narrow passage ahead? Sideways the robot is 33 cm + folded arm (~39 cm) wide across the
    // gap, forward only 25 cm. If the path within the lookahead (or the robot itself) sits on
    // costmap cost >= narrow_cost, only the +-x axes count as aligned (face forward/backward).
    // Gap test independent of the inflation settings: from each path point, look perpendicular to
    // the path; an obstacle (inscribed or lethal) within narrow_half_width on BOTH sides = a gap
    // narrower than 2 x narrow_half_width.
    bool narrow = false;
    if (narrow_half_width_ > 0.0 && costmap_ros_) {
      auto * cm = costmap_ros_->getCostmap();
      const double res = cm->getResolution();
      auto blocked = [&](double wx, double wy) {
          unsigned int mx, my;
          if (!cm->worldToMap(wx, wy, mx, my)) {
            return false;
          }
          const unsigned char c = cm->getCost(mx, my);
          return c >= 253 && c != 255;
        };
      auto side_hit = [&](double px, double py, double nx, double ny) {
          for (double d = res; d <= narrow_half_width_; d += res) {
            if (blocked(px + nx * d, py + ny * d)) {
              return true;
            }
          }
          return false;
        };
      for (size_t i = closest; i <= target && !narrow; ++i) {
        const size_t j = std::min(i + 1, n - 1), k = (i > 0) ? i - 1 : 0;
        double tx2 = path.x(j) - path.x(k), ty2 = path.y(j) - path.y(k);
        const double l = std::hypot(tx2, ty2);
        if (l < 1e-6) {
          continue;
        }
        const double nx = -ty2 / l, ny = tx2 / l;   // left normal
        if (side_hit(path.x(i), path.y(i), nx, ny) && side_hit(path.x(i), path.y(i), -nx, -ny)) {
          narrow = true;
        }
      }
    }
    if (narrow != last_narrow_) {
      RCLCPP_INFO(logger_, "AxisAlignCritic: %s", narrow ? "narrow passage ahead -> forward/backward only" :
        "open space -> any axis");
      last_narrow_ = narrow;
    }

    const auto & yaws = data.trajectories.yaws;
    const size_t batch = yaws.shape(0), steps = yaws.shape(1);
    if (batch != data.costs.shape(0) || steps == 0) {
      return;
    }
    // Robot axis k (0 = +x lidar/front, 1 = +y, 2 = -x, 3 = -y) moving along the path: its error
    // is the angle between (yaw + k*pi/2) and the path direction, plus a preference penalty, so
    // the lidar side leads whenever it can (it is the only sensor that sees the front 210 deg).
    // In a narrow gap the sideways axes are not allowed.
    const double pen[4] = {0.0, side_penalty_, back_penalty_, side_penalty_};
    for (size_t b = 0; b < batch; ++b) {
      double sum = 0.0;
      for (size_t t = 0; t < steps; ++t) {
        double best = 1e9;
        for (int k = 0; k < 4; ++k) {
          if (narrow && (k == 1 || k == 3)) {
            continue;
          }
          const double e = std::fabs(angles::shortest_angular_distance(ref, yaws(b, t) + k * M_PI_2));
          best = std::min(best, std::max(0.0, e - deadband_) + pen[k]);
        }
        sum += best;
      }
      data.costs(b) += static_cast<float>(std::pow(sum / steps * weight_, power_));
    }
  }

protected:
  unsigned int power_{1};
  float weight_{4.0f};
  float threshold_to_consider_{0.5f};
  float lookahead_{0.6f};
  double deadband_{0.05};
  double narrow_half_width_{0.22};
  double side_penalty_{0.6};
  double back_penalty_{0.6};
  bool last_narrow_{false};
};

}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(mppi::critics::AxisAlignCritic, mppi::critics::CriticFunction)
