// Runtime position-loop gains (P and I, registers 21 and 23) for a gain scheduler.
//
// A joint that declares `p_coefficient` / `i_coefficient` command interfaces lets a controller change
// its servo's P and I while the stack runs. The servo's own PID is untouched: only its gains move.
//   - Command negative, NaN or inf = the parameter value (the xacro's joint_gains). A controller sends
//     a negative value (-1): forward_command_controller drops a whole message that holds a NaN.
//   - Otherwise rounded and clamped to [p_min, p_max] / [0, i_max] (joint, else hardware <param>,
//     else 16..32 and 0). i_max defaults to 0: runtime I stays off until it is raised on purpose.
//   - Watchdog: the commands only count while the GPIO `gains/heartbeat` command keeps changing
//     (the scheduler counts up every cycle). Unchanged for longer than `gain_timeout_s` (0.5 s), or
//     NaN, or no such GPIO: the parameter values. A scheduler that dies cannot leave gains behind.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "so101_hardware/servo_gains.hpp"

namespace so101_hardware
{

struct GainBounds
{
  int p_min = 16;
  int p_max = 32;
  int i_max = 0;
};

// Joint <param>, else hardware <param>, else 16 / 32 / 0. Throws std::invalid_argument when a value
// is not an integer in 0..254, p_min > p_max, or the parameter gains of the joint lie outside the
// bounds (the fallback must itself be allowed).
inline GainBounds resolve_gain_bounds(
  const hardware_interface::HardwareInfo & info, const hardware_interface::ComponentInfo & joint,
  const ServoGains & defaults)
{
  const GainBounds fallback;
  GainBounds b;
  b.p_min = detail::resolve_gain(info, joint, "p_min", fallback.p_min);
  b.p_max = detail::resolve_gain(info, joint, "p_max", fallback.p_max);
  b.i_max = detail::resolve_gain(info, joint, "i_max", fallback.i_max);
  if (b.p_min > b.p_max) {
    throw std::invalid_argument("joint " + joint.name + ": p_min " + std::to_string(b.p_min) + " > p_max " +
                                std::to_string(b.p_max));
  }
  if (defaults.p < b.p_min || defaults.p > b.p_max) {
    throw std::invalid_argument("joint " + joint.name + ": p_coefficient " + std::to_string(defaults.p) +
                                " is outside p_min..p_max " + std::to_string(b.p_min) + ".." + std::to_string(b.p_max));
  }
  if (defaults.i > b.i_max) {
    throw std::invalid_argument("joint " + joint.name + ": i_coefficient " + std::to_string(defaults.i) +
                                " is above i_max " + std::to_string(b.i_max));
  }
  return b;
}

// Register value for a runtime gain command: the default for a negative value, NaN or inf, else
// rounded and clamped.
inline int gain_from_command(double command, int fallback, int lo, int hi)
{
  if (!std::isfinite(command) || command < 0.0) {
    return fallback;
  }
  return static_cast<int>(std::lround(std::clamp(command, static_cast<double>(lo), static_cast<double>(hi))));
}

// P and I to apply for one joint: the commands within bounds while the heartbeat is fresh, else
// the parameter gains. D always stays at its parameter value.
inline ServoGains gains_target(double p_cmd, double i_cmd, bool fresh, const ServoGains & defaults, const GainBounds & b)
{
  ServoGains g = defaults;
  if (fresh) {
    g.p = gain_from_command(p_cmd, defaults.p, b.p_min, b.p_max);
    g.i = gain_from_command(i_cmd, defaults.i, 0, b.i_max);
  }
  return g;
}

// Watchdog on the heartbeat command. update() once per write() cycle with the present command and
// time. Fresh only after the value has CHANGED at least once since restart() (a stale value from
// before an activation does not count) and the last change is at most `timeout_s` old. NaN / inf
// starts over.
class Heartbeat
{
public:
  explicit Heartbeat(double timeout_s = 0.5) : timeout_s_(timeout_s) {}

  bool update(double value, double now_s)
  {
    if (!std::isfinite(value)) {
      restart();
      return false;
    }
    if (has_prev_ && value != prev_) {
      changed_once_ = true;
      changed_s_ = now_s;
    }
    has_prev_ = true;
    prev_ = value;
    return fresh(now_s);
  }

  bool fresh(double now_s) const
  {
    return changed_once_ && now_s - changed_s_ <= timeout_s_;
  }

  void restart()
  {
    has_prev_ = false;
    changed_once_ = false;
  }

  double timeout_s() const {return timeout_s_;}

private:
  double timeout_s_;
  bool has_prev_ = false;
  bool changed_once_ = false;
  double prev_ = 0.0;
  double changed_s_ = 0.0;
};

// Registers 21..23 (P, D, I) as written in one SYNC WRITE.
inline std::vector<uint8_t> gain_bytes(const ServoGains & g)
{
  auto u8 = [](int v) {return static_cast<uint8_t>(std::clamp(v, 0, 254));};
  return {u8(g.p), u8(g.d), u8(g.i)};
}

}  // namespace so101_hardware
