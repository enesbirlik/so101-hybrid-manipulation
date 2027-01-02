#include "so101_hardware/so101_hardware.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace so101_hardware
{

using CallbackReturn = hardware_interface::SystemInterface::CallbackReturn;
using hardware_interface::return_type;

namespace
{
const rclcpp::Logger LOGGER = rclcpp::get_logger("SO101Hardware");
constexpr int RESYNC_TICKS = 23;   // 2 deg

std::string param(const hardware_interface::HardwareInfo & info, const std::string & key, const std::string & fallback)
{
  const auto it = info.hardware_parameters.find(key);
  return it == info.hardware_parameters.end() || it->second.empty() ? fallback : it->second;
}

int homing_offset_from_register(uint16_t raw)
{
  return decode_sm(raw, 11);
}
}  // namespace

CallbackReturn SO101Hardware::on_init(const hardware_interface::HardwareComponentInterfaceParams & params)
{
  if (hardware_interface::SystemInterface::on_init(params) != CallbackReturn::SUCCESS) {
    return CallbackReturn::ERROR;
  }
  const auto & info = get_hardware_info();
  port_ = param(info, "port", "");
  acceleration_ = std::stoi(param(info, "acceleration", "0"));
  goal_speed_ = std::stoi(param(info, "goal_speed", "0"));
  max_failures_ = std::stoi(param(info, "max_bus_failures", "5"));
  const std::string calibration_file = param(
    info, "calibration_file",
    ament_index_cpp::get_package_share_directory("so101_bringup") + "/config/so101_calibration.yaml");

  YAML::Node cal;
  try {
    cal = YAML::LoadFile(calibration_file)["joints"];
  } catch (const YAML::Exception & e) {
    RCLCPP_FATAL(LOGGER, "cannot read %s: %s", calibration_file.c_str(), e.what());
    return CallbackReturn::ERROR;
  }
  for (const auto & joint : info.joints) {
    const auto c = cal[joint.name];
    if (!c) {
      RCLCPP_FATAL(LOGGER, "joint %s is not calibrated in %s", joint.name.c_str(), calibration_file.c_str());
      return CallbackReturn::ERROR;
    }
    JointCalibration j;
    j.name = joint.name;
    j.id = static_cast<uint8_t>(c["id"].as<int>());
    j.homing_offset = c["homing_offset"].as<int>();
    j.range_min = c["range_min"].as<int>();
    j.range_max = c["range_max"].as<int>();
    j.zero = c["zero"].as<int>();
    j.direction = c["direction"].as<int>();
    joints_.push_back(j);
    ids_.push_back(j.id);
    // joint <param>, else hardware <param>, else the built-in gains / full torque
    try {
      gains_.push_back(resolve_gains(info, joint));
      torque_ceiling_.push_back(resolve_torque_limit(info, joint));
    } catch (const std::invalid_argument & e) {
      RCLCPP_FATAL(LOGGER, "%s", e.what());
      return CallbackReturn::ERROR;
    }
    torque_applied_.push_back(torque_ceiling_.back());
    FrictionModel fm;
    try {
      auto num = [&](const char * key, double fallback) {
          const std::string * t = detail::find_param(joint.parameters, key);
          return t ? std::stod(*t) : fallback;
        };
      fm.base_ticks = num("friction_base_ticks", 0.0);
      fm.k_ticks_per_cm = num("friction_k_ticks_per_cm", 0.0);
    } catch (const std::exception & e) {
      RCLCPP_FATAL(LOGGER, "%s: bad friction parameter (%s)", joint.name.c_str(), e.what());
      return CallbackReturn::ERROR;
    }
    fm.arm = joint.name == "shoulder_lift" ? GravityArm::shoulder_lift :
      joint.name == "elbow_flex" ? GravityArm::elbow_flex : GravityArm::none;
    friction_.push_back(fm);
    auto has = [](const auto & interfaces) {
        return std::any_of(interfaces.begin(), interfaces.end(), [](const auto & i) {return i.name == "torque_limit";});
      };
    torque_command_.push_back(has(joint.command_interfaces));
    torque_state_.push_back(has(joint.state_interfaces));
    auto has_both = [](const auto & interfaces) {
        auto one = [&](const char * n) {
            return std::any_of(interfaces.begin(), interfaces.end(), [&](const auto & i) {return i.name == n;});
          };
        return one("p_coefficient") && one("i_coefficient");
      };
    gain_command_.push_back(has_both(joint.command_interfaces));
    gain_state_.push_back(has_both(joint.state_interfaces));
    gain_allowed_.push_back(gain_command_.back());
    try {
      gain_bounds_.push_back(gain_command_.back() ? resolve_gain_bounds(info, joint, gains_.back()) : GainBounds{});
    } catch (const std::invalid_argument & e) {
      RCLCPP_FATAL(LOGGER, "%s", e.what());
      return CallbackReturn::ERROR;
    }
  }
  gains_applied_ = gains_;
  friction_fraction_ = std::stod(param(info, "friction_fraction", "0.0"));
  friction_rate_ = std::stod(param(info, "friction_rate_deg_s", "20.0")) * M_PI / 180.0;
  friction_v_on_ = std::stod(param(info, "friction_v_on", "0.003"));
  friction_state_.assign(joints_.size(), FrictionOffset{});
  if (friction_fraction_ > 0.0) {
    std::string f;
    for (size_t i = 0; i < joints_.size(); ++i) {
      if (friction_[i].base_ticks > 0.0) {
        f += (f.empty() ? "" : ", ") + joints_[i].name + " " + std::to_string(friction_[i].base_ticks).substr(0, 4) +
             (friction_[i].k_ticks_per_cm != 0.0 ? " + " + std::to_string(friction_[i].k_ticks_per_cm).substr(0, 4) + "/cm" : "");
      }
    }
    RCLCPP_INFO(LOGGER, "friction offset %.2f x breakaway (ticks: %s), %.0f deg/s", friction_fraction_, f.c_str(),
                friction_rate_ * 180.0 / M_PI);
  }
  // Telemetry interfaces are optional: all four on every joint, or none.
  telemetry_ = std::all_of(info.joints.begin(), info.joints.end(), [](const auto & joint) {
      return std::count_if(joint.state_interfaces.begin(), joint.state_interfaces.end(), [](const auto & si) {
               return si.name == "load" || si.name == "current" || si.name == "temperature" || si.name == "voltage";
             }) == 4;
    });
  torque_gpio_ = std::any_of(info.gpios.begin(), info.gpios.end(), [](const auto & gpio) {
      return gpio.name == "torque" && !gpio.command_interfaces.empty() &&
             gpio.command_interfaces.front().name == "enable";
    });
  heartbeat_gpio_ = std::any_of(info.gpios.begin(), info.gpios.end(), [](const auto & gpio) {
      return gpio.name == "gains" && std::any_of(gpio.command_interfaces.begin(), gpio.command_interfaces.end(),
               [](const auto & ci) {return ci.name == "heartbeat";});
    });
  heartbeat_ = Heartbeat(std::stod(param(info, "gain_timeout_s", "0.5")));
  std::string runtime_gains;
  for (size_t i = 0; i < joints_.size(); ++i) {
    if (gain_command_[i]) {
      runtime_gains += (runtime_gains.empty() ? ", runtime P/I on " : " ") + joints_[i].name + " (P " +
                       std::to_string(gain_bounds_[i].p_min) + ".." + std::to_string(gain_bounds_[i].p_max) +
                       ", I 0.." + std::to_string(gain_bounds_[i].i_max) + ")";
    }
  }
  if (!runtime_gains.empty() && !heartbeat_gpio_) {
    RCLCPP_WARN(LOGGER, "runtime gain interfaces without the gains/heartbeat GPIO: the commands are never used");
  }
  std::string runtime_limits;
  for (size_t i = 0; i < joints_.size(); ++i) {
    if (torque_command_[i]) {
      runtime_limits += (runtime_limits.empty() ? ", runtime torque limit on " : " ") + joints_[i].name + "/torque_limit";
    }
  }
  RCLCPP_INFO(LOGGER, "%zu joints from %s%s%s%s%s", joints_.size(), calibration_file.c_str(),
              telemetry_ ? ", with load/current/temperature/voltage" : "",
              torque_gpio_ ? ", torque switch on torque/enable" : "", runtime_limits.c_str(), runtime_gains.c_str());
  return CallbackReturn::SUCCESS;
}

CallbackReturn SO101Hardware::on_configure(const rclcpp_lifecycle::State &)
{
  try {
    const std::string port = port_.empty() ? FeetechBus::find_port() : port_;
    bus_ = std::make_unique<FeetechBus>(port);
    RCLCPP_INFO(LOGGER, "bus open: %s", port.c_str());
    // Same startup check as `so101_calibrate.py check`: every servo answers and still has the
    // homing offset the calibration was made with (a swapped servo or lost EEPROM would not).
    for (const auto & j : joints_) {
      if (!bus_->ping(j.id)) {
        RCLCPP_FATAL(LOGGER, "%s (id %d) does not answer", j.name.c_str(), j.id);
        bus_.reset();
        return CallbackReturn::ERROR;
      }
      const int offset = homing_offset_from_register(bus_->read_u16(j.id, HOMING_OFFSET));
      if (offset != j.homing_offset) {
        RCLCPP_FATAL(LOGGER, "%s (id %d): homing offset %d, calibration says %d: recalibrate",
                     j.name.c_str(), j.id, offset, j.homing_offset);
        bus_.reset();
        return CallbackReturn::ERROR;
      }
    }
    // Runtime gains are written many times per minute. With the EEPROM lock off they would go to
    // flash and wear it: only allowed on a servo whose lock is on.
    for (size_t i = 0; i < joints_.size(); ++i) {
      if (!gain_command_[i]) {
        continue;
      }
      const auto lock = bus_->read(joints_[i].id, EEPROM_LOCK, 1);
      gain_allowed_[i] = !lock.empty() && lock[0] == 1;
      if (!gain_allowed_[i]) {
        RCLCPP_ERROR(LOGGER, "%s (id %d): EEPROM lock is off, runtime gains disabled on this joint (they would wear the flash)",
                     joints_[i].name.c_str(), joints_[i].id);
      }
    }
  } catch (const FeetechError & e) {
    RCLCPP_FATAL(LOGGER, "%s", e.what());
    bus_.reset();
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn SO101Hardware::on_activate(const rclcpp_lifecycle::State &)
{
  std::vector<ServoReading> servos;
  if (!read_bus(servos)) {
    RCLCPP_FATAL(LOGGER, "cannot read the joints");
    return CallbackReturn::ERROR;
  }
  try {
    // Hold where the arm is: goal = present position before the torque comes on, and the
    // commands start at the present position, so nothing jumps.
    for (size_t i = 0; i < joints_.size(); ++i) {
      const auto & j = joints_[i];
      const double q = to_rad(j, servos[i].ticks);
      set_state(j.name + "/position", q);
      set_state(j.name + "/velocity", 0.0);
      set_command(j.name + "/position", q);
      // RAM only (the EEPROM lock stays on), so the factory gains return after a power cycle.
      bus_->write_u8(j.id, P_COEFFICIENT, static_cast<uint8_t>(gains_[i].p));
      bus_->write_u8(j.id, D_COEFFICIENT, static_cast<uint8_t>(gains_[i].d));
      bus_->write_u8(j.id, I_COEFFICIENT, static_cast<uint8_t>(gains_[i].i));
      bus_->write_u8(j.id, ACCELERATION, static_cast<uint8_t>(acceleration_));
      bus_->write_u16(j.id, GOAL_SPEED, static_cast<uint16_t>(goal_speed_));
      bus_->write_u16(j.id, GOAL_POSITION, static_cast<uint16_t>(servos[i].ticks));
      // the limit before the torque comes on, so a lowered one is never exceeded
      bus_->write(j.id, TORQUE_LIMIT, torque_limit_bytes(torque_ceiling_[i]));
      torque_applied_[i] = torque_ceiling_[i];
      if (torque_command_[i]) {
        set_command(j.name + "/torque_limit", std::numeric_limits<double>::quiet_NaN());  // a stale runtime value does not come back
      }
      if (torque_state_[i]) {
        set_state(j.name + "/torque_limit", static_cast<double>(torque_ceiling_[i]));
      }
      gains_applied_[i] = gains_[i];
      if (gain_command_[i]) {  // a stale scheduler value does not come back
        set_command(j.name + "/p_coefficient", std::numeric_limits<double>::quiet_NaN());
        set_command(j.name + "/i_coefficient", std::numeric_limits<double>::quiet_NaN());
      }
      if (gain_state_[i]) {
        set_state(j.name + "/p_coefficient", static_cast<double>(gains_[i].p));
        set_state(j.name + "/i_coefficient", static_cast<double>(gains_[i].i));
      }
      bus_->write_u8(j.id, TORQUE_ENABLE, 1);
      // Again with the torque on: the servo ignores a 0 (no limit) written with the torque off and keeps the
      // last profile a tool used, while the registers read 0 (gripper held at 13 deg/s, 2027-01-02).
      bus_->write_u8(j.id, ACCELERATION, static_cast<uint8_t>(acceleration_));
      bus_->write_u16(j.id, GOAL_SPEED, static_cast<uint16_t>(goal_speed_));
    }
  } catch (const FeetechError & e) {
    RCLCPP_FATAL(LOGGER, "%s", e.what());
    return CallbackReturn::ERROR;
  }
  present_ticks_.clear();
  for (const auto & s : servos) {
    present_ticks_.push_back(s.ticks);
  }
  torque_on_ = true;
  resync_ = false;
  reset_friction();
  gains_resend_ = false;
  heartbeat_.restart();
  heartbeat_was_fresh_ = false;
  if (heartbeat_gpio_) {
    set_command("gains/heartbeat", std::numeric_limits<double>::quiet_NaN());
    set_state("gains/heartbeat", 0.0);
  }
  if (torque_gpio_) {
    set_command("torque/enable", 1.0);
    set_state("torque/enable", 1.0);
  }
  failures_ = 0;
  std::string gains;
  for (size_t i = 0; i < joints_.size(); ++i) {
    gains += (i ? ", " : "") + joints_[i].name + " " + std::to_string(gains_[i].p) + "/" +
             std::to_string(gains_[i].d) + "/" + std::to_string(gains_[i].i) + " " +
             std::to_string(torque_ceiling_[i] / 10) + "." + std::to_string(torque_ceiling_[i] % 10) + "%";
  }
  RCLCPP_INFO(LOGGER, "torque on, holding the present pose (P/D/I torque limit: %s)", gains.c_str());
  return CallbackReturn::SUCCESS;
}

CallbackReturn SO101Hardware::on_deactivate(const rclcpp_lifecycle::State &)
{
  // Torque stays on: switching it off here would drop the arm. Release it by hand with
  // `python3 tools/so101_calibrate.py off` while supporting the arm.
  RCLCPP_WARN(LOGGER, "deactivated, torque stays on (release: tools/so101_calibrate.py off, support the arm)");
  return CallbackReturn::SUCCESS;
}

CallbackReturn SO101Hardware::on_cleanup(const rclcpp_lifecycle::State &)
{
  bus_.reset();
  return CallbackReturn::SUCCESS;
}

void SO101Hardware::reset_friction()
{
  for (auto & f : friction_state_) {
    f.reset();
  }
  last_write_s_ = std::numeric_limits<double>::quiet_NaN();
}

double SO101Hardware::to_rad(const JointCalibration & c, int ticks) const
{
  return c.direction * (ticks - c.zero) * 2.0 * M_PI / TICKS_PER_TURN;
}

int SO101Hardware::to_ticks(const JointCalibration & c, double rad) const
{
  return c.zero + static_cast<int>(std::lround(c.direction * rad * TICKS_PER_TURN / (2.0 * M_PI)));
}

bool SO101Hardware::read_bus(std::vector<ServoReading> & servos)
{
  // 56..70 in one go: position, speed, load, voltage, temperature, (64..68 unused here), current.
  // 6 x 15 bytes, about 1.5 ms of the 10 ms period at 1 Mbps.
  constexpr uint8_t SIZE = PRESENT_CURRENT + 2 - PRESENT_POSITION;
  auto u16 = [](const std::vector<uint8_t> & d, uint8_t addr) {
      return static_cast<uint16_t>(d[addr - PRESENT_POSITION] | (d[addr - PRESENT_POSITION + 1] << 8));
    };
  try {
    const auto data = bus_->sync_read(ids_, PRESENT_POSITION, SIZE);
    servos.clear();
    for (size_t i = 0; i < data.size(); ++i) {
      const auto & d = data[i];
      ServoReading s;
      s.ticks = decode_sm(u16(d, PRESENT_POSITION), 15);
      s.speed = decode_sm(u16(d, PRESENT_POSITION + 2), 15);
      s.load = joints_[i].direction * decode_sm(u16(d, PRESENT_LOAD), 10) * 0.1;
      s.voltage = d[PRESENT_VOLTAGE - PRESENT_POSITION] * 0.1;
      s.temperature = d[PRESENT_TEMPERATURE - PRESENT_POSITION];
      s.current = std::abs(decode_sm(u16(d, PRESENT_CURRENT), 15)) * 0.0065;
      servos.push_back(s);
    }
    return true;
  } catch (const FeetechError & e) {
    RCLCPP_WARN_THROTTLE(LOGGER, *rclcpp::Clock::make_shared(), 1000, "bus read: %s", e.what());
    return false;
  }
}

return_type SO101Hardware::read(const rclcpp::Time &, const rclcpp::Duration &)
{
  std::vector<ServoReading> servos;
  if (!read_bus(servos)) {
    // A missed reply now and then is normal on this bus; keep the last state.
    if (++failures_ >= max_failures_) {
      RCLCPP_FATAL(LOGGER, "%d bus reads failed in a row", failures_);
      return return_type::ERROR;
    }
    return return_type::OK;
  }
  failures_ = 0;
  present_ticks_.clear();
  for (size_t i = 0; i < joints_.size(); ++i) {
    const auto & j = joints_[i];
    const auto & s = servos[i];
    present_ticks_.push_back(s.ticks);
    set_state(j.name + "/position", to_rad(j, s.ticks));
    set_state(j.name + "/velocity", j.direction * s.speed * 2.0 * M_PI / TICKS_PER_TURN);
    if (telemetry_) {
      set_state(j.name + "/load", s.load);
      set_state(j.name + "/current", s.current);
      set_state(j.name + "/temperature", s.temperature);
      set_state(j.name + "/voltage", s.voltage);
    }
  }
  if (torque_gpio_) {
    set_state("torque/enable", torque_on_ ? 1.0 : 0.0);
  }
  for (size_t i = 0; i < joints_.size(); ++i) {
    if (torque_state_[i]) {
      set_state(joints_[i].name + "/torque_limit", static_cast<double>(torque_applied_[i]));
    }
    if (gain_state_[i]) {
      set_state(joints_[i].name + "/p_coefficient", static_cast<double>(gains_applied_[i].p));
      set_state(joints_[i].name + "/i_coefficient", static_cast<double>(gains_applied_[i].i));
    }
  }
  if (heartbeat_gpio_) {
    set_state("gains/heartbeat", heartbeat_was_fresh_ ? 1.0 : 0.0);   // 1 = the runtime gains are in use
  }
  return return_type::OK;
}

void SO101Hardware::set_torque(bool on)
{
  try {
    if (on) {
      // goal = present pose first, so the servos do not pull towards an old goal
      std::vector<std::vector<uint8_t>> goals;
      for (const int t : present_ticks_) {
        goals.push_back({static_cast<uint8_t>(t & 0xFF), static_cast<uint8_t>(t >> 8)});
      }
      bus_->sync_write(ids_, GOAL_POSITION, goals);
      hold_ticks_ = present_ticks_;
      resync_ = true;
      reset_friction();
    }
    bus_->sync_write(ids_, TORQUE_ENABLE, std::vector<std::vector<uint8_t>>(ids_.size(), {on ? uint8_t{1} : uint8_t{0}}));
    if (on) {
      // Precaution: the limits again, in case a torque on resets them (not seen, not ruled out).
      std::vector<std::vector<uint8_t>> limits;
      for (const int v : torque_applied_) {
        limits.push_back(torque_limit_bytes(v));
      }
      bus_->sync_write(ids_, TORQUE_LIMIT, limits);
      gains_resend_ = true;   // the same precaution for the runtime gains
    }
    torque_on_ = on;
    RCLCPP_INFO(LOGGER, on ? "torque on, holding the present pose" : "torque off: the arm moves freely");
  } catch (const FeetechError & e) {
    // the command stays: tried again next cycle
    RCLCPP_WARN_THROTTLE(LOGGER, *rclcpp::Clock::make_shared(), 1000, "torque switch: %s", e.what());
  }
}

void SO101Hardware::write_torque_limits()
{
  // Only the joints whose runtime command changed the limit, in one SYNC WRITE (no reply, about
  // 0.1 ms on the bus). Nothing is sent in the cycles where nothing changed.
  std::vector<uint8_t> ids;
  std::vector<std::vector<uint8_t>> data;
  std::vector<std::pair<size_t, int>> changed;
  for (size_t i = 0; i < joints_.size(); ++i) {
    if (!torque_command_[i]) {
      continue;
    }
    const auto value = torque_limit_from_command(get_command<double>(joints_[i].name + "/torque_limit"), torque_ceiling_[i]);
    if (value && *value != torque_applied_[i]) {
      ids.push_back(joints_[i].id);
      data.push_back(torque_limit_bytes(*value));
      changed.emplace_back(i, *value);
    }
  }
  if (ids.empty()) {
    return;
  }
  try {
    bus_->sync_write(ids, TORQUE_LIMIT, data);
  } catch (const FeetechError & e) {
    // the command stays: tried again next cycle
    RCLCPP_WARN_THROTTLE(LOGGER, *rclcpp::Clock::make_shared(), 1000, "torque limit: %s", e.what());
    return;
  }
  for (const auto & [i, value] : changed) {
    RCLCPP_INFO_THROTTLE(LOGGER, *rclcpp::Clock::make_shared(), 500, "%s torque limit %d.%d %%",
                         joints_[i].name.c_str(), value / 10, value % 10);
    torque_applied_[i] = value;
  }
}

void SO101Hardware::write_gains(double now_s)
{
  // P/D/I of the joints whose target changed, in one SYNC WRITE of registers 21..23 (RAM: the
  // EEPROM lock was checked on configure). Nothing is sent in the cycles where nothing changed.
  bool any = false;
  for (size_t i = 0; i < joints_.size(); ++i) {
    any = any || gain_allowed_[i];
  }
  if (!any) {
    return;
  }
  const bool fresh = heartbeat_gpio_ && heartbeat_.update(get_command<double>("gains/heartbeat"), now_s);
  if (fresh != heartbeat_was_fresh_) {
    if (fresh) {
      RCLCPP_INFO(LOGGER, "gain scheduler heartbeat: runtime gains in use");
    } else {
      RCLCPP_WARN(LOGGER, "gain scheduler heartbeat lost or stopped (> %.2f s): back to the parameter gains",
                  heartbeat_.timeout_s());
    }
    heartbeat_was_fresh_ = fresh;
  }
  std::vector<uint8_t> ids;
  std::vector<std::vector<uint8_t>> data;
  std::vector<std::pair<size_t, ServoGains>> changed;
  for (size_t i = 0; i < joints_.size(); ++i) {
    if (!gain_allowed_[i]) {
      continue;
    }
    const auto & name = joints_[i].name;
    const auto g = gains_target(get_command<double>(name + "/p_coefficient"), get_command<double>(name + "/i_coefficient"),
                                fresh, gains_[i], gain_bounds_[i]);
    const auto & a = gains_applied_[i];
    if (gains_resend_ || g.p != a.p || g.i != a.i || g.d != a.d) {
      ids.push_back(joints_[i].id);
      data.push_back(gain_bytes(g));
      changed.emplace_back(i, g);
    }
  }
  if (ids.empty()) {
    gains_resend_ = false;
    return;
  }
  try {
    bus_->sync_write(ids, P_COEFFICIENT, data);
    gains_resend_ = false;
  } catch (const FeetechError & e) {
    // the targets stay: tried again next cycle
    RCLCPP_WARN_THROTTLE(LOGGER, *rclcpp::Clock::make_shared(), 1000, "gains: %s", e.what());
    return;
  }
  for (const auto & [i, g] : changed) {
    RCLCPP_DEBUG(LOGGER, "%s P %d I %d", joints_[i].name.c_str(), g.p, g.i);
    gains_applied_[i] = g;
  }
}

return_type SO101Hardware::write(const rclcpp::Time & time, const rclcpp::Duration &)
{
  if (torque_gpio_) {
    const double enable = get_command<double>("torque/enable");
    if (std::isfinite(enable) && (enable > 0.5) != torque_on_ && present_ticks_.size() == joints_.size()) {
      set_torque(enable > 0.5);
    }
  }
  // Before the goals, so a lowered limit is in place when a close command arrives in the same cycle.
  write_torque_limits();
  write_gains(time.seconds());
  if (!torque_on_) {
    return return_type::OK;  // limp: no goals to send
  }
  std::vector<int> targets;
  std::vector<double> cmds;
  for (const auto & j : joints_) {
    cmds.push_back(get_command<double>(j.name + "/position"));
    if (!std::isfinite(cmds.back())) {
      return return_type::OK;  // no command yet
    }
  }
  const double now = time.seconds();
  const double dt = std::isfinite(last_write_s_) ? now - last_write_s_ : 0.0;
  last_write_s_ = now;
  auto cmd_of = [&](const char * name) {
      for (size_t k = 0; k < joints_.size(); ++k) {
        if (joints_[k].name == name) {return cmds[k];}
      }
      return 0.0;
    };
  const double lift = cmd_of("shoulder_lift"), elbow = cmd_of("elbow_flex"), wrist = cmd_of("wrist_flex");
  bool near_hold = true;
  for (size_t i = 0; i < joints_.size(); ++i) {
    const auto & j = joints_[i];
    double cmd = cmds[i];
    if (friction_fraction_ > 0.0 && friction_[i].base_ticks > 0.0 && !resync_) {
      const auto & fm = friction_[i];
      const double arm = gravity_arm_cm(fm.arm, lift, elbow, wrist);
      cmd += friction_state_[i].update(cmd, dt, friction_fraction_, 2.0 * M_PI / TICKS_PER_TURN, friction_rate_,
                                       friction_v_on_, [&](int d) {return breakaway_ticks(fm, arm, d);});
    }
    // Never past the calibrated range (the servos' own position limits as well).
    targets.push_back(std::clamp(to_ticks(j, cmd), j.range_min, j.range_max));
    if (resync_ && std::abs(targets.back() - hold_ticks_[i]) > RESYNC_TICKS) {
      near_hold = false;
    }
  }
  if (resync_) {
    if (near_hold) {
      resync_ = false;
      RCLCPP_INFO(LOGGER, "position commands match the held pose again");
    } else {
      targets = hold_ticks_;
      RCLCPP_WARN_THROTTLE(LOGGER, *rclcpp::Clock::make_shared(), 5000,
        "holding: the position commands are not at the pose the torque came on at; restart the controllers");
    }
  }
  std::vector<std::vector<uint8_t>> goals;
  for (const int t : targets) {
    goals.push_back({static_cast<uint8_t>(t & 0xFF), static_cast<uint8_t>(t >> 8)});
  }
  try {
    bus_->sync_write(ids_, GOAL_POSITION, goals);
  } catch (const FeetechError & e) {
    RCLCPP_WARN_THROTTLE(LOGGER, *rclcpp::Clock::make_shared(), 1000, "bus write: %s", e.what());
  }
  return return_type::OK;
}

}  // namespace so101_hardware

PLUGINLIB_EXPORT_CLASS(so101_hardware::SO101Hardware, hardware_interface::SystemInterface)
