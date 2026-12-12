// ros2_control SystemInterface that simulates the SO-101's six ST3215 servos with the measured servo model
// (servo_model.hpp), for a simulator that moves like the real arm. It exports whatever interfaces the URDF
// declares (the same as so101_hardware/SO101Hardware), applies the same host-side friction pre-compensation
// and the same calibrated range clamp, and fills the telemetry states with plausible values.
//
// Hardware <param>s: servo_model_file (YAML, default share/so101_hardware/config/servo_model.yaml),
// calibration_file (as the real plugin), initial_positions_deg (space-separated, joint order), plus the
// real plugin's friction_* params. Joint params as the real plugin.
//
// Contact: a simulator that sees a joint held back by contact (the jaws on a cube, the hand on the table)
// publishes it on `blocked_topic` (sensor_msgs/JointState, default /sim/blocked: name, the position where
// it is stopped, effort = the side the obstacle is on: +1 = it cannot go lower, -1 = higher). A joint that
// has moved into the obstacle is put back at that position, as the real servo stalls on it and reports
// the stall position (the pick checks the grip from it); moving away is free. Messages older than 0.2 s
// are ignored.

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "so101_hardware/friction_offset.hpp"
#include "so101_hardware/servo_model.hpp"
#include "yaml-cpp/yaml.h"

namespace so101_hardware
{

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
using hardware_interface::return_type;

namespace
{
const rclcpp::Logger LOGGER = rclcpp::get_logger("SO101SimServo");

std::string hw_param(const hardware_interface::HardwareInfo & info, const std::string & key, const std::string & fallback)
{
  auto it = info.hardware_parameters.find(key);
  return it == info.hardware_parameters.end() ? fallback : it->second;
}

std::string joint_param(const hardware_interface::ComponentInfo & joint, const std::string & key)
{
  auto it = joint.parameters.find(key);
  return it == joint.parameters.end() ? "" : it->second;
}

bool has_interface(const std::vector<hardware_interface::InterfaceInfo> & list, const std::string & name)
{
  return std::any_of(list.begin(), list.end(), [&](const auto & i) {return i.name == name;});
}
}  // namespace

class SO101SimServo : public hardware_interface::SystemInterface
{
public:
  CallbackReturn on_init(const hardware_interface::HardwareComponentInterfaceParams & params) override
  {
    if (hardware_interface::SystemInterface::on_init(params) != CallbackReturn::SUCCESS) {
      return CallbackReturn::ERROR;
    }
    const auto & info = get_hardware_info();
    const std::string share = ament_index_cpp::get_package_share_directory("so101_hardware");
    const std::string model_file = hw_param(info, "servo_model_file", share + "/config/servo_model.yaml");
    const std::string cal_file = hw_param(
      info, "calibration_file",
      ament_index_cpp::get_package_share_directory("so101_bringup") + "/config/so101_calibration.yaml");
    YAML::Node model, cal;
    try {
      model = YAML::LoadFile(model_file)["joints"];
      cal = YAML::LoadFile(cal_file)["joints"];
    } catch (const YAML::Exception & e) {
      RCLCPP_FATAL(LOGGER, "cannot read %s / %s: %s", model_file.c_str(), cal_file.c_str(), e.what());
      return CallbackReturn::ERROR;
    }
    std::vector<double> init;
    {
      std::istringstream ss(hw_param(info, "initial_positions_deg", ""));
      double v;
      while (ss >> v) {init.push_back(v * M_PI / 180.0);}
    }
    for (size_t i = 0; i < info.joints.size(); ++i) {
      const auto & j = info.joints[i];
      Joint s;
      s.name = j.name;
      const auto m = model[j.name] ? model[j.name] : model["default"];
      if (m) {
        s.p.kp = m["kp"].as<double>(s.p.kp);
        s.p.vmax = m["vmax"].as<double>(s.p.vmax);
        s.p.base = m["base"].as<double>(s.p.base);
        s.p.k = m["k"].as<double>(s.p.k);
        s.p.kinetic = m["kinetic"].as<double>(s.p.kinetic);
        s.p.delay = m["delay"].as<int>(s.p.delay);
        s.p.sag = m["sag"].as<double>(s.p.sag);
      }
      if (const auto c = cal[j.name]) {
        const int zero = c["zero"].as<int>(), dir = c["direction"].as<int>();
        const double a = dir * (c["range_min"].as<int>() - zero) * ServoModel::TICK;
        const double b = dir * (c["range_max"].as<int>() - zero) * ServoModel::TICK;
        s.lo = std::min(a, b);
        s.hi = std::max(a, b);
      }
      s.arm = j.name == "shoulder_lift" ? GravityArm::shoulder_lift :
        j.name == "elbow_flex" ? GravityArm::elbow_flex : GravityArm::none;
      const std::string fb = joint_param(j, "friction_base_ticks"), fk = joint_param(j, "friction_k_ticks_per_cm");
      s.friction.base_ticks = fb.empty() ? 0.0 : std::stod(fb);
      s.friction.k_ticks_per_cm = fk.empty() ? 0.0 : std::stod(fk);
      s.friction.arm = s.arm;
      double x0 = i < init.size() ? init[i] : 0.0;
      for (const auto & si : j.state_interfaces) {
        if (si.name == "position" && !si.initial_value.empty() && i >= init.size()) {
          x0 = std::stod(si.initial_value);
        }
      }
      s.servo.reset(std::clamp(x0, s.lo, s.hi), s.p.delay);
      s.last = s.servo.read();
      s.telemetry = has_interface(j.state_interfaces, "load");
      s.torque_state = has_interface(j.state_interfaces, "torque_limit");
      s.torque_cmd = has_interface(j.command_interfaces, "torque_limit");
      s.gain_state = has_interface(j.state_interfaces, "p_coefficient");
      s.gain_cmd = has_interface(j.command_interfaces, "p_coefficient");
      const std::string p = joint_param(j, "p_coefficient");
      s.p_default = p.empty() ? 16.0 : std::stod(p);
      const std::string tl = joint_param(j, "torque_limit");
      s.torque_limit = tl.empty() ? 1000.0 : std::stod(tl);
      joints_.push_back(s);
    }
    friction_fraction_ = std::stod(hw_param(info, "friction_fraction", "0.0"));
    friction_rate_ = std::stod(hw_param(info, "friction_rate_deg_s", "20.0")) * M_PI / 180.0;
    friction_v_on_ = std::stod(hw_param(info, "friction_v_on", "0.003"));
    torque_gpio_ = std::any_of(info.gpios.begin(), info.gpios.end(), [](const auto & g) {return g.name == "torque";});
    heartbeat_gpio_ = std::any_of(info.gpios.begin(), info.gpios.end(), [](const auto & g) {return g.name == "gains";});
    if (auto node = get_node()) {
      clock_ = node->get_clock();
      blocked_sub_ = node->create_subscription<sensor_msgs::msg::JointState>(
        hw_param(info, "blocked_topic", "/sim/blocked"), 10,
        [this](const sensor_msgs::msg::JointState::SharedPtr msg) {
          const double now = clock_->now().seconds();
          std::lock_guard<std::mutex> lock(blocked_mutex_);
          for (size_t k = 0; k < msg->name.size() && k < msg->position.size(); ++k) {
            const double side = k < msg->effort.size() ? msg->effort[k] : 0.0;
            if (side != 0.0) {blocked_[msg->name[k]] = {msg->position[k], side, now};}
          }
        });
    }
    RCLCPP_INFO(LOGGER, "simulated ST3215 servos (%s), friction offset %.2f%s", model_file.c_str(), friction_fraction_,
                blocked_sub_ ? ", contact from /sim/blocked" : "");
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State &) override
  {
    for (auto & s : joints_) {
      s.offset.reset();
      set_command(s.name + "/position", s.servo.read());   // hold the present pose, like the real plugin
    }
    return CallbackReturn::SUCCESS;
  }

  return_type read(const rclcpp::Time &, const rclcpp::Duration & period) override
  {
    const double dt = std::max(1e-3, period.seconds());
    for (auto & s : joints_) {
      const double x = s.servo.read();
      set_state(s.name + "/position", x);
      set_state(s.name + "/velocity", (x - s.last) / dt);
      s.last = x;
      if (s.telemetry) {
        // load %: how hard the P loop pushes (error over ~30 ticks = full), plus the gravity hold
        const double err_ticks = (s.goal - s.servo.true_position()) / ServoModel::TICK;
        const double load = std::clamp(100.0 * err_ticks / 30.0, -100.0, 100.0);
        set_state(s.name + "/load", load);
        set_state(s.name + "/current", 0.005 + 0.01 * std::abs(load));
        set_state(s.name + "/temperature", 32.0);
        set_state(s.name + "/voltage", 12.0);
      }
      if (s.torque_state) {set_state(s.name + "/torque_limit", s.torque_limit);}
      if (s.gain_state) {
        set_state(s.name + "/p_coefficient", s.p_applied > 0 ? s.p_applied : s.p_default);
        set_state(s.name + "/i_coefficient", 0.0);
      }
    }
    if (torque_gpio_) {set_state("torque/enable", torque_on_ ? 1.0 : 0.0);}
    if (heartbeat_gpio_) {set_state("gains/heartbeat", 0.0);}
    return return_type::OK;
  }

  return_type write(const rclcpp::Time &, const rclcpp::Duration & period) override
  {
    const double dt = std::max(1e-3, period.seconds());
    if (torque_gpio_) {
      const double en = get_command<double>("torque/enable");
      if (std::isfinite(en)) {torque_on_ = en > 0.5;}
    }
    std::vector<double> cmd(joints_.size(), std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < joints_.size(); ++i) {
      auto & s = joints_[i];
      cmd[i] = get_command<double>(s.name + "/position");
      if (s.torque_cmd) {
        const double t = get_command<double>(s.name + "/torque_limit");
        if (std::isfinite(t)) {s.torque_limit = std::clamp(t, 0.0, 1000.0);}
      }
      if (s.gain_cmd) {
        const double p = get_command<double>(s.name + "/p_coefficient");
        s.p_applied = std::isfinite(p) && p >= 0.0 ? p : -1.0;
      }
    }
    auto value_of = [&](const char * name) {
        for (size_t k = 0; k < joints_.size(); ++k) {
          if (joints_[k].name == name) {return std::isfinite(cmd[k]) ? cmd[k] : joints_[k].servo.read();}
        }
        return 0.0;
      };
    const double lift = value_of("shoulder_lift"), elbow = value_of("elbow_flex"), wrist = value_of("wrist_flex");
    std::unordered_map<std::string, Blocked> blocked;
    if (clock_) {
      std::unique_lock<std::mutex> lock(blocked_mutex_, std::try_to_lock);   // never wait in the control loop
      if (lock.owns_lock()) {
        const double now = clock_->now().seconds();
        for (const auto & [name, b] : blocked_) {
          if (now - b.stamp < 0.2) {blocked.emplace(name, b);}
        }
      }
    }
    for (size_t i = 0; i < joints_.size(); ++i) {
      auto & s = joints_[i];
      const double arm = gravity_arm_cm(s.arm, lift, elbow, wrist);
      if (torque_on_ && std::isfinite(cmd[i])) {
        double c = cmd[i];
        if (friction_fraction_ > 0.0 && s.friction.base_ticks > 0.0) {
          c += s.offset.update(c, dt, friction_fraction_, ServoModel::TICK, friction_rate_, friction_v_on_,
                               [&](int d) {return breakaway_ticks(s.friction, arm, d);});
        }
        s.goal = std::clamp(c, s.lo, s.hi);
      } else {
        s.goal = s.servo.true_position();   // limp or no command yet: stays where it is
      }
      // the P loop's speed scales with the servo's P (fitted at the URDF's per-joint P)
      ServoModelParams p = s.p;
      if (s.p_applied > 0.0 && s.p_default > 0.0) {p.kp *= s.p_applied / s.p_default;}
      s.servo.step(p, s.goal, arm, dt);
      if (const auto b = blocked.find(s.name); b != blocked.end()) {
        const double w = b->second.position;
        if ((s.servo.true_position() - w) * b->second.side < 0.0) {s.servo.block_at(w);}   // moved into it
      }
    }
    return return_type::OK;
  }

private:
  struct Joint
  {
    std::string name;
    ServoModelParams p;
    ServoModel servo;
    FrictionModel friction;
    FrictionOffset offset;
    GravityArm arm = GravityArm::none;
    double lo = -M_PI, hi = M_PI;
    double goal = 0.0, last = 0.0;
    double torque_limit = 1000.0, p_default = 16.0, p_applied = -1.0;
    bool telemetry = false, torque_state = false, torque_cmd = false, gain_state = false, gain_cmd = false;
  };
  std::vector<Joint> joints_;
  double friction_fraction_ = 0.0, friction_rate_ = 0.0, friction_v_on_ = 0.003;
  bool torque_gpio_ = false, heartbeat_gpio_ = false, torque_on_ = true;
  struct Blocked
  {
    double position = 0.0, side = 0.0, stamp = 0.0;
  };
  std::mutex blocked_mutex_;
  std::unordered_map<std::string, Blocked> blocked_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr blocked_sub_;
};

}  // namespace so101_hardware

PLUGINLIB_EXPORT_CLASS(so101_hardware::SO101SimServo, hardware_interface::SystemInterface)
