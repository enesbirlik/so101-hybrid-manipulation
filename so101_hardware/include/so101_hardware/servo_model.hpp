#pragma once

// One ST3215 joint as the real arm moves it (port of scripts/servo_model.py, fitted to recorded sweeps by
// scripts/fit_servo_model.py). The ideal simulated joint follows its command; this one
//   - aims at a whole tick,
//   - sticks in gear friction until the error reaches a breakaway that grows with the gravity load,
//   - then moves at kp x error (at most vmax) until the error is below kinetic x breakaway,
//   - settles sag x moment arm ticks short of its goal under gravity (P-loop steady-state error),
//   - and reads back tick-rounded, `delay` control cycles late.

#include <algorithm>
#include <cmath>
#include <deque>

namespace so101_hardware
{

struct ServoModelParams
{
  double kp = 20.0;        // 1/s
  double vmax = 3.0;       // rad/s
  double base = 4.0;       // breakaway with no load, ticks
  double k = 0.0;          // breakaway per cm of moment arm against gravity, ticks/cm
  double kinetic = 0.3;    // moving stops below kinetic x breakaway
  int delay = 1;           // read-back delay, control cycles
  double sag = 0.0;        // steady-state error under gravity, ticks per cm of moment arm
};

class ServoModel
{
public:
  static constexpr double TICK = 2.0 * M_PI / 4096.0;

  void reset(double x, int delay = 0)
  {
    x_ = x;
    moving_ = false;
    reads_.assign(std::max(0, delay) + 1, std::round(x / TICK) * TICK);   // the first readings are the start pose
  }

  // Something the joint pushes against (a cube in the jaws, the table) stops it at x: it stays there,
  // stuck, until the goal moves away from the obstacle. The readings already in flight are kept.
  void block_at(double x)
  {
    x_ = x;
    moving_ = false;
  }

  // Advance by dt toward the goal `goal_rad` with gravity moment arm `arm_cm`; `sub` internal steps.
  void step(const ServoModelParams & p, double goal_rad, double arm_cm, double dt, int sub = 10)
  {
    const double g = std::round(goal_rad / TICK) * TICK - p.sag * arm_cm * TICK;
    const double h = dt / sub;
    for (int s = 0; s < sub; ++s) {
      const double e = g - x_;
      const int d = e > 0.0 ? 1 : -1;
      const double br = p.base > 0.0 ? std::max(1.0, p.base - p.k * arm_cm * d) * TICK : 0.0;
      if (!moving_ && std::abs(e) >= br && std::abs(e) > 0.0) {
        moving_ = true;
      }
      if (moving_) {
        if (std::abs(e) < p.kinetic * br || std::abs(e) < 0.5 * TICK) {
          moving_ = false;
        } else {
          const double v = std::clamp(p.kp * e, -p.vmax, p.vmax);
          const double stepx = v * h;
          x_ += std::abs(stepx) < std::abs(e) ? stepx : e;
        }
      }
    }
    reads_.push_back(std::round(x_ / TICK) * TICK);
    while (static_cast<int>(reads_.size()) > std::max(0, p.delay) + 1) {
      reads_.pop_front();
    }
  }

  // What the bus reads back now (delayed, tick-rounded).
  double read() const {return reads_.empty() ? x_ : reads_.front();}
  double true_position() const {return x_;}
  bool moving() const {return moving_;}

private:
  double x_ = 0.0;
  bool moving_ = false;
  std::deque<double> reads_;
};

}  // namespace so101_hardware
