#!/usr/bin/env python

import glob
import os
import sys
from collections import deque
import math
import numpy as np

try:
    sys.path.append(glob.glob('**/*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
import ai_knowledge as data
from ai_knowledge import Status

# Executor is responsible for moving the vehicle around
# In this implementation it only needs to match the steering and speed so that we arrive at provided waypoints
# BONUS TODO: implement different speed limits so that planner would also provide speed target speed in addition to direction
class Executor(object):
  def __init__(self, knowledge, vehicle):
    self.vehicle = vehicle
    self.knowledge = knowledge
    self.target_pos = knowledge.get_location()
    
  #Update the executor at some intervals to steer the car in desired direction
  def update(self, time_elapsed):
    status = self.knowledge.get_status()
    if status == Status.DRIVING:
      dest = self.knowledge.get_current_destination()
      self.update_control(dest, [1], time_elapsed)
    elif status == Status.HEALING:
      dest = self.knowledge.get_current_destination()
      self.update_control(dest, [0], time_elapsed)

  def update_control(self, destination, additional_vars, delta_time):
    control = carla.VehicleControl()

    # HEALING mode: steer away from obstacle and keep moving
    if additional_vars[0] == 0:
      obstacle_side = self.knowledge.memory.get('obstacle_side', 1.0)
      control.steer = float(-obstacle_side * 0.8)
      control.throttle = 0.6
      control.brake = 0.0
      control.hand_brake = False
      self.vehicle.apply_control(control)
      return

    transform = self.vehicle.get_transform()
    location = transform.location

    # 2D vector from vehicle to destination
    dx = destination.x - location.x
    dy = destination.y - location.y
    dist = math.sqrt(dx * dx + dy * dy)

    if dist < 1.0:
      control.brake = 1.0
      self.vehicle.apply_control(control)
      return

    to_dest = np.array([dx / dist, dy / dist, 0.0])

    # Vehicle forward vector (normalized)
    fwd = transform.get_forward_vector()
    fwd_arr = np.array([fwd.x, fwd.y, 0.0])
    fwd_len = np.linalg.norm(fwd_arr)
    if fwd_len > 0:
      fwd_arr = fwd_arr / fwd_len

    # Angle to destination using arccos of dot product
    dot = float(np.clip(np.dot(fwd_arr, to_dest), -1.0, 1.0))
    angle = math.acos(dot)

    # Cross product determines left (-) or right (+) turn
    cross = fwd_arr[0] * to_dest[1] - fwd_arr[1] * to_dest[0]
    steer = math.copysign(min(1.0, angle / (math.pi / 2.0)), cross)

    # Speed control using target_speed from knowledge
    target_speed = float(self.knowledge.memory.get('target_speed', 30.0))
    v = self.vehicle.get_velocity()
    current_speed = 3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)

    if target_speed <= 0:
      throttle = 0.0
      brake = 1.0
    elif current_speed < target_speed:
      throttle = min(0.8, 0.3 + 0.5 * (target_speed - current_speed) / target_speed)
      brake = 0.0
    else:
      throttle = 0.0
      brake = 0.3

    # Slow down on sharp turns
    if angle > math.pi / 3.0:
      throttle *= 0.5

    control.steer = float(steer)
    control.throttle = float(throttle)
    control.brake = float(brake)
    control.hand_brake = False
    self.vehicle.apply_control(control)

# Planner is responsible for creating a plan for moving around
# In our case it creates a list of waypoints to follow so that vehicle arrives at destination
# Alternatively this can also provide a list of waypoints to try avoid crashing or 'uncrash' itself
class Planner(object):
  def __init__(self, knowledge, vehicle):
    self.knowledge = knowledge
    self.vehicle = vehicle
    self.path = deque([])

  # Create a map of waypoints to follow to the destination and save it
  def make_plan(self, source, destination):
    self.path = self.build_path(source,destination)
    self.update_plan()
    self.knowledge.update_destination(self.get_current_destination())
  
  # Function that is called at time intervals to update ai-state
  def update(self, time_elapsed):
    self.update_plan()
    self.knowledge.update_destination(self.get_current_destination())
  
  #Update internal state to make sure that there are waypoints to follow and that we have not arrived yet
  def update_plan(self):
    if len(self.path) == 0:
      return

    while len(self.path) > 0 and self.knowledge.arrived_at(self.path[0]):
      self.path.popleft()

    if len(self.path) == 0:
      self.knowledge.update_status(Status.ARRIVED)
    else:
      self.knowledge.update_status(Status.DRIVING)

  #get current destination 
  def get_current_destination(self):
    status = self.knowledge.get_status()
    #if we are driving, then the current destination is next waypoint
    if status == Status.DRIVING:
      #TODO: Take into account traffic lights and other cars
      return self.path[0]
    if status == Status.ARRIVED:
      return self.knowledge.get_location()
    if status == Status.HEALING:
      #TODO: Implement crash handling. Probably needs to be done by following waypoint list to exit the crash site.
      #Afterwards needs to remake the path.
      return self.knowledge.get_location()
    if status == Status.CRASHED:
      #TODO: implement function for crash handling, should provide map of wayoints to move towards to for exiting crash state. 
      #You should use separate waypoint list for that, to not mess with the original path. 
      return self.knowledge.get_location()
    #otherwise destination is same as current position
    return self.knowledge.get_location()

  def build_path(self, source, destination):
    self.path = deque([])
    carla_map = self.vehicle.get_world().get_map()
    current_wp = carla_map.get_waypoint(source.location)
    dst_loc = carla.Location(destination)
    step_dist = 2.0
    visited = set()
    visited.add(current_wp.id)

    for _ in range(1000):
      if current_wp.transform.location.distance(dst_loc) < 5.0:
        break

      next_wps = [wp for wp in current_wp.next(step_dist) if wp.id not in visited]
      if not next_wps:
        break

      # Greedily pick the waypoint closest to destination
      current_wp = min(next_wps, key=lambda wp: wp.transform.location.distance(dst_loc))
      visited.add(current_wp.id)
      self.path.append(current_wp.transform.location)

    self.path.append(destination)
    return self.path


