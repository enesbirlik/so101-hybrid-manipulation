#include <gtest/gtest.h>

#include <cmath>

#include "so101_hardware/friction_offset.hpp"

using so101_hardware::FrictionModel;
using so101_hardware::FrictionOffset;
using so101_hardware::GravityArm;
using so101_hardware::breakaway_ticks;
using so101_hardware::gravity_arm_cm;

namespace
{
constexpr double D = M_PI / 180.0;
constexpr double TICK = 2.0 * M_PI / 4096.0;
}

TEST(FrictionOffset, GravityArmsMatchTheModel)
{
  // look / mid / extended (lift, elbow, wrist_flex) against the URDF values of 2026-12-10
  EXPECT_NEAR(gravity_arm_cm(GravityArm::shoulder_lift, -74.3 * D, 41.4 * D, 90 * D), -1.0, 0.1);
  EXPECT_NEAR(gravity_arm_cm(GravityArm::shoulder_lift, -20 * D, 10 * D, 60 * D), 8.0, 0.1);
  EXPECT_NEAR(gravity_arm_cm(GravityArm::shoulder_lift, 0.0, 0.0, 45 * D), 11.7, 0.1);
  EXPECT_NEAR(gravity_arm_cm(GravityArm::elbow_flex, -20 * D, 10 * D, 60 * D), 13.2, 0.1);
  EXPECT_EQ(gravity_arm_cm(GravityArm::none, 1.0, 1.0, 1.0), 0.0);
}

TEST(FrictionOffset, BreakawayGrowsAgainstGravity)
{
  FrictionModel lift{4.0, 1.5, GravityArm::shoulder_lift};
  EXPECT_NEAR(breakaway_ticks(lift, 11.7, -1), 21.55, 1e-9);   // lifting at full stretch (measured 20)
  EXPECT_EQ(breakaway_ticks(lift, 11.7, +1), 1.0);              // with gravity: floor (measured 1)
  EXPECT_EQ(breakaway_ticks(lift, 0.0, +1), 4.0);
  EXPECT_EQ(breakaway_ticks(lift, 5.0, 0), 0.0);                // no direction yet: no offset
}

TEST(FrictionOffset, LeadsInTheDirectionOfMotionAndKeepsItAtRest)
{
  FrictionOffset f;
  auto b = [](int) {return 10.0;};
  const double dt = 0.01, rate = 20 * D;
  double cmd = 0.0, off = 0.0;
  for (int k = 0; k < 100; ++k) {   // 1 s at +0.05 rad/s
    cmd += 0.05 * dt;
    off = f.update(cmd, dt, 0.7, TICK, rate, 0.003, b);
  }
  EXPECT_EQ(f.direction(), 1);
  EXPECT_NEAR(off, 7.0 * TICK, 1e-9);
  for (int k = 0; k < 100; ++k) {   // standing still: same lean
    off = f.update(cmd, dt, 0.7, TICK, rate, 0.003, b);
  }
  EXPECT_NEAR(off, 7.0 * TICK, 1e-9);
  // turning: the offset crosses over at the rate limit, no step
  double prev = off, max_step = 0.0;
  for (int k = 0; k < 100; ++k) {
    cmd -= 0.05 * dt;
    off = f.update(cmd, dt, 0.7, TICK, rate, 0.003, b);
    max_step = std::max(max_step, std::abs(off - prev));
    prev = off;
  }
  EXPECT_EQ(f.direction(), -1);
  EXPECT_NEAR(off, -7.0 * TICK, 1e-9);
  EXPECT_LE(max_step, rate * dt + 1e-12);
  f.reset();
  EXPECT_EQ(f.offset(), 0.0);
  EXPECT_EQ(f.direction(), 0);
}

TEST(FrictionOffset, NoDirectionFromNoise)
{
  FrictionOffset f;
  double off = 0.0;
  for (int k = 0; k < 200; ++k) {   // +-1e-5 rad jitter around 0
    off = f.update((k % 2 ? 1e-5 : -1e-5), 0.01, 0.7, TICK, 0.35, 0.003, [](int) {return 10.0;});
  }
  EXPECT_EQ(f.direction(), 0);
  EXPECT_EQ(off, 0.0);
}
