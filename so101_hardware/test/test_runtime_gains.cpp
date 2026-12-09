#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "hardware_interface/component_parser.hpp"
#include "hardware_interface/hardware_info.hpp"
#include "so101_hardware/feetech_bus.hpp"
#include "so101_hardware/runtime_gains.hpp"

using hardware_interface::ComponentInfo;
using hardware_interface::HardwareInfo;
using so101_hardware::GainBounds;
using so101_hardware::Heartbeat;
using so101_hardware::ServoGains;
using so101_hardware::gain_bytes;
using so101_hardware::gain_from_command;
using so101_hardware::gains_target;
using so101_hardware::resolve_gain_bounds;

namespace
{
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

ComponentInfo joint(const std::string & name)
{
  ComponentInfo j;
  j.name = name;
  return j;
}

ServoGains gains(int p, int d, int i)
{
  ServoGains g;
  g.p = p;
  g.d = d;
  g.i = i;
  return g;
}
}  // namespace

TEST(RuntimeGains, RegisterAddresses)
{
  // P, D, I are consecutive u8 registers: one SYNC WRITE of 3 bytes at 21 sets all three
  EXPECT_EQ(so101_hardware::P_COEFFICIENT, 21);
  EXPECT_EQ(so101_hardware::D_COEFFICIENT, 22);
  EXPECT_EQ(so101_hardware::I_COEFFICIENT, 23);
  EXPECT_EQ(so101_hardware::EEPROM_LOCK, 55);
}

TEST(RuntimeGains, DefaultBounds)
{
  const auto b = resolve_gain_bounds(HardwareInfo{}, joint("shoulder_lift"), gains(24, 32, 0));
  EXPECT_EQ(b.p_min, 16);
  EXPECT_EQ(b.p_max, 32);
  EXPECT_EQ(b.i_max, 0);   // runtime I off until raised on purpose
}

TEST(RuntimeGains, JointBeatsHardwareBeatsDefault)
{
  HardwareInfo info;
  info.hardware_parameters["p_max"] = "28";
  info.hardware_parameters["i_max"] = "4";
  auto j = joint("elbow_flex");
  j.parameters["i_max"] = "8";
  const auto b = resolve_gain_bounds(info, j, gains(24, 32, 0));
  EXPECT_EQ(b.p_min, 16);
  EXPECT_EQ(b.p_max, 28);
  EXPECT_EQ(b.i_max, 8);
}

TEST(RuntimeGains, InconsistentBoundsRejected)
{
  auto j = joint("shoulder_lift");
  j.parameters["p_min"] = "30";
  j.parameters["p_max"] = "20";
  EXPECT_THROW(resolve_gain_bounds(HardwareInfo{}, j, gains(24, 32, 0)), std::invalid_argument);
  // the parameter gains (the fallback) must lie inside the bounds
  EXPECT_THROW(resolve_gain_bounds(HardwareInfo{}, joint("a"), gains(40, 32, 0)), std::invalid_argument);
  EXPECT_THROW(resolve_gain_bounds(HardwareInfo{}, joint("a"), gains(12, 32, 0)), std::invalid_argument);
  EXPECT_THROW(resolve_gain_bounds(HardwareInfo{}, joint("a"), gains(24, 32, 2)), std::invalid_argument);
  auto k = joint("a");
  k.parameters["p_max"] = "300";
  EXPECT_THROW(resolve_gain_bounds(HardwareInfo{}, k, gains(24, 32, 0)), std::invalid_argument);
}

TEST(RuntimeGains, CommandRoundedAndClamped)
{
  EXPECT_EQ(gain_from_command(24.4, 24, 16, 32), 24);
  EXPECT_EQ(gain_from_command(24.6, 24, 16, 32), 25);
  EXPECT_EQ(gain_from_command(100.0, 24, 16, 32), 32);
  EXPECT_EQ(gain_from_command(3.0, 0, 0, 0), 0);    // i_max 0: never any I
}

TEST(RuntimeGains, NaNOrNegativeMeansTheParameter)
{
  // negative: what a controller sends (forward_command_controller drops messages with a NaN)
  EXPECT_EQ(gain_from_command(-1.0, 24, 16, 32), 24);
  EXPECT_EQ(gain_from_command(-1.0, 0, 0, 6), 0);
  EXPECT_EQ(gain_from_command(-0.4, 24, 16, 32), 24);
  EXPECT_EQ(gain_from_command(NaN, 24, 16, 32), 24);
  EXPECT_EQ(gain_from_command(std::numeric_limits<double>::infinity(), 24, 16, 32), 24);
}

TEST(RuntimeGains, TargetOnlyWhileFresh)
{
  const auto def = gains(24, 32, 0);
  GainBounds b;
  b.i_max = 6;
  const auto on = gains_target(30.0, 4.0, true, def, b);
  EXPECT_EQ(on.p, 30);
  EXPECT_EQ(on.i, 4);
  EXPECT_EQ(on.d, 32);   // D is never changed at runtime
  const auto off = gains_target(30.0, 4.0, false, def, b);
  EXPECT_EQ(off.p, 24);
  EXPECT_EQ(off.i, 0);
  const auto clamped = gains_target(50.0, 20.0, true, def, b);
  EXPECT_EQ(clamped.p, 32);
  EXPECT_EQ(clamped.i, 6);
}

TEST(RuntimeGains, HeartbeatNeedsAChange)
{
  Heartbeat h(0.5);
  EXPECT_FALSE(h.update(7.0, 0.0));    // a value alone (maybe stale) is not a heartbeat
  EXPECT_FALSE(h.update(7.0, 0.05));
  EXPECT_TRUE(h.update(8.0, 0.10));    // it changed: fresh
  EXPECT_TRUE(h.update(9.0, 0.15));
}

TEST(RuntimeGains, HeartbeatTimesOut)
{
  Heartbeat h(0.5);
  h.update(1.0, 0.0);
  EXPECT_TRUE(h.update(2.0, 0.05));
  EXPECT_TRUE(h.update(2.0, 0.50));    // unchanged, but within 0.5 s of the last change
  EXPECT_FALSE(h.update(2.0, 0.60));   // scheduler stopped: stale
  EXPECT_TRUE(h.update(3.0, 0.70));    // it comes back on the next change
}

TEST(RuntimeGains, HeartbeatNaNAndRestart)
{
  Heartbeat h(0.5);
  h.update(1.0, 0.0);
  EXPECT_TRUE(h.update(2.0, 0.05));
  EXPECT_FALSE(h.update(NaN, 0.10));   // NaN: back to the parameters at once
  EXPECT_FALSE(h.update(3.0, 0.15));   // and it needs a new change after it
  EXPECT_TRUE(h.update(4.0, 0.20));
  h.restart();                         // activation
  EXPECT_FALSE(h.update(5.0, 0.25));
  EXPECT_TRUE(h.update(6.0, 0.30));
}

TEST(RuntimeGains, RegisterEncoding)
{
  EXPECT_EQ(gain_bytes(gains(24, 32, 0)), (std::vector<uint8_t>{24, 32, 0}));
  EXPECT_EQ(gain_bytes(gains(300, -1, 4)), (std::vector<uint8_t>{254, 0, 4}));   // clamped, never wraps
}

// The p_coefficient / i_coefficient interfaces, the bound params and the heartbeat GPIO survive URDF parsing.
TEST(RuntimeGains, FromParsedUrdf)
{
  const std::string urdf = R"(<?xml version="1.0"?>
<robot name="r">
  <link name="base"/>
  <link name="l1"/>
  <joint name="shoulder_lift" type="revolute">
    <parent link="base"/><child link="l1"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <ros2_control name="arm" type="system">
    <hardware><plugin>so101_hardware/SO101Hardware</plugin><param name="i_max">4</param></hardware>
    <joint name="shoulder_lift">
      <param name="p_coefficient">24</param>
      <param name="p_max">30</param>
      <command_interface name="position"/>
      <command_interface name="p_coefficient"/>
      <command_interface name="i_coefficient"/>
      <state_interface name="position"/>
      <state_interface name="p_coefficient"/>
      <state_interface name="i_coefficient"/>
    </joint>
    <gpio name="gains">
      <command_interface name="heartbeat"/>
      <state_interface name="heartbeat"/>
    </gpio>
  </ros2_control>
</robot>)";
  const auto infos = hardware_interface::parse_control_resources_from_urdf(urdf);
  ASSERT_EQ(infos.size(), 1u);
  ASSERT_EQ(infos[0].joints.size(), 1u);
  const auto & j = infos[0].joints[0];
  const auto g = so101_hardware::resolve_gains(infos[0], j);
  const auto b = resolve_gain_bounds(infos[0], j, g);
  EXPECT_EQ(g.p, 24);
  EXPECT_EQ(b.p_max, 30);
  EXPECT_EQ(b.i_max, 4);
  ASSERT_EQ(j.command_interfaces.size(), 3u);
  EXPECT_EQ(j.command_interfaces[1].name, "p_coefficient");
  EXPECT_EQ(j.command_interfaces[2].name, "i_coefficient");
  ASSERT_EQ(infos[0].gpios.size(), 1u);
  EXPECT_EQ(infos[0].gpios[0].name, "gains");
  EXPECT_EQ(infos[0].gpios[0].command_interfaces[0].name, "heartbeat");
}
