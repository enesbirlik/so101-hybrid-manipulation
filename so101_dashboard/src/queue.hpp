// The task queue: steps written like the CLI ("pick 52", "place 20 -18", "stack 57", "fast 53 17 6",
// "push 53 20 5", "knock 51 mid top", "look"), run one after the other through the TaskRunner. A failed step stops it.
// GUI thread only (no lock); the steps can be saved to and loaded from a text file.
#pragma once

#include <string>
#include <vector>

#include "ros_link.hpp"

namespace so101_dashboard
{

class TaskRunner;

struct QueueStep
{
  enum class Kind {Pick, Place, Stack, Fast, Push, Knock, Look};
  Kind kind = Kind::Look;
  int cube = -1;        // pick / stack (the cube below) / fast / push / knock
  float x = 0, y = 0;   // place / fast / push target [m]
  float yaw = NAN;      // place: cube yaw [deg], NaN = any
  int dir = 0;          // knock: index into TOPPLE_DIRS
  bool top = false;     // knock: top level only
  std::string text() const;   // as it would be typed
};

// One step from a line; false (and why) when it does not parse.
bool parse_step(const std::string & line, QueueStep & out, std::string & why);

// Starts the next step whenever no task runs; call once per frame, the panel open or not.
void run_queue(State & state, TaskRunner & tasks);
// The QUEUE panel.
void draw_queue(State & state, TaskRunner & tasks, bool * open);
// Adds a step (the "+Q" buttons of the cube actions).
void queue_add(const QueueStep & step);
// RUN (from the first step not done yet); the test hook's queue_run
void queue_start();

}  // namespace so101_dashboard
