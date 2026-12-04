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
    getParam(narrow_cost_, "narrow_cost", 60);   // 0 = never switch to forward/backward-only
    RCLCPP_INFO(
      logger_, "AxisAlignCritic: power %d, weight %.2f, lookahead %.2f m, deadband %.3f rad, "
      "off within %.2f m of goal, narrow_cost %d", power_, weight_, lookahead_, deadband_,
      threshold_to_consider_, narrow_cost_);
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
    bool narrow = false;
    if (narrow_cost_ > 0 && costmap_ros_) {
      auto * cm = costmap_ros_->getCostmap();
      unsigned int mx, my;
      auto check = [&](double wx, double wy) {
          if (cm->worldToMap(wx, wy, mx, my) && cm->getCost(mx, my) >= narrow_cost_ &&
            cm->getCost(mx, my) != 255)
          {
            narrow = true;
          }
        };
      check(rx, ry);
      for (size_t i = closest; i <= target && !narrow; ++i) {
        check(path.x(i), path.y(i));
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
    const double quarter = narrow ? M_PI : M_PI_2;   // axis period: +-x only, or +-x and +-y
    for (size_t b = 0; b < batch; ++b) {
      double sum = 0.0;
      for (size_t t = 0; t < steps; ++t) {
        const double d = std::fabs(angles::shortest_angular_distance(ref, yaws(b, t)));  // [0, pi]
        const double m = std::fmod(d, quarter);                                         // [0, pi/2)
        const double e = std::min(m, quarter - m);                                      // [0, pi/4]
        sum += std::max(0.0, e - deadband_);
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
  int narrow_cost_{60};
  bool last_narrow_{false};
};

}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(mppi::critics::AxisAlignCritic, mppi::critics::CriticFunction)
