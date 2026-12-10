// Friction pre-compensation: the goal is put ahead of the command, in the direction of motion, by a
// fraction of the joint's breakaway (how far the goal must lead before a resting joint moves).
//
// Measured 2026-12-10 (1-tick goal steps from rest, so101_data/gains/20261210/breakaway.jsonl):
// shoulder_lift 4 ticks both ways in the folded LOOK pose, but 16 / 20 ticks against gravity and 1
// with it at mid / full stretch; elbow_flex 10-16 against, 1-3 with; pan 6-8; wrist_flex 4-7. The
// gears' friction grows with the gravity load, so the breakaway of a lift / elbow move is
//     max(1, base - k * arm_cm * dir)
// with arm_cm the horizontal moment arm of the load about the joint (+ = the arm hangs out in front,
// gravity pulls the joint the + way) and dir = +1 / -1 the direction of motion.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace so101_hardware
{

enum class GravityArm { none, shoulder_lift, elbow_flex };

struct FrictionModel
{
  double base_ticks = 0.0;      // breakaway with no gravity load
  double k_ticks_per_cm = 0.0;  // + per cm of moment arm against gravity (- with it)
  GravityArm arm = GravityArm::none;
};

// Horizontal moment arm [cm] of the load about shoulder_lift / elbow_flex, from the joint angles
// [rad, the controllers' convention]. Mass-weighted mid points of the links and the hand (upper arm
// 0.3, forearm 0.3 / 0.4, hand 0.4 / 0.6), fitted to the URDF as sums of cosines (exact for a planar
// chain, < 0.1 mm off): look -1.0 / 11.0 cm, mid 8.0 / 13.2 cm, extended 11.7 / 13.7 cm.
inline double gravity_arm_cm(GravityArm arm, double lift, double elbow, double wrist)
{
  switch (arm) {
    case GravityArm::shoulder_lift:
      return 100.0 * (0.0985 * std::cos(lift - 1.3269) + 0.0764 * std::cos(lift + elbow - 0.0535) +
                      0.0244 * std::cos(lift + elbow + wrist + 0.0001));
    case GravityArm::elbow_flex:
      return 100.0 * (0.1112 * std::cos(lift + elbow - 0.0526) + 0.0367 * std::cos(lift + elbow + wrist));
    default:
      return 0.0;
  }
}

inline double breakaway_ticks(const FrictionModel & m, double arm_cm, int dir)
{
  if (dir == 0) {
    return 0.0;
  }
  return std::max(1.0, m.base_ticks - m.k_ticks_per_cm * arm_cm * dir);
}

// Per joint: direction from the command's own velocity (low-passed; the last direction is kept while
// the command stands still, so the joint keeps leaning the way it came), and the offset moves to its
// new value at a limited rate (no goal step when the direction turns).
class FrictionOffset
{
public:
  // `breakaway(dir)` in ticks for the present pose; returns the offset [rad] to add to the command.
  template<class Breakaway>
  double update(double cmd, double dt, double fraction, double tick_rad, double rate_rad_s, double v_on, Breakaway breakaway)
  {
    if (!std::isfinite(prev_) || dt <= 0.0) {
      prev_ = cmd;
      return offset_;
    }
    const double v = (cmd - prev_) / dt;
    prev_ = cmd;
    vf_ += dt / (TAU + dt) * (v - vf_);
    if (std::abs(vf_) > v_on) {
      dir_ = vf_ > 0.0 ? 1 : -1;
    }
    const double target = dir_ * fraction * breakaway(dir_) * tick_rad;
    const double step = rate_rad_s * dt;
    offset_ += std::clamp(target - offset_, -step, step);
    return offset_;
  }

  void reset()
  {
    prev_ = std::numeric_limits<double>::quiet_NaN();
    vf_ = 0.0;
    dir_ = 0;
    offset_ = 0.0;
  }

  int direction() const {return dir_;}
  double offset() const {return offset_;}

private:
  static constexpr double TAU = 0.05;   // s, command velocity low-pass
  double prev_ = std::numeric_limits<double>::quiet_NaN();
  double vf_ = 0.0;
  int dir_ = 0;
  double offset_ = 0.0;
};

}  // namespace so101_hardware
