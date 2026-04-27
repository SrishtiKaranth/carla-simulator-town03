#!/usr/bin/env python

import glob
import os
import sys

try:
    sys.path.append(glob.glob('**/*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import weakref
import math
import carla
import ai_knowledge as data
from ai_knowledge import Status


# Monitor is responsible for reading the data from the sensors and telling it to the knowledge
# TODO: Implement other sensors (lidar and depth sensors mainly)
# TODO: Use carla API to read whether car is at traffic lights and their status, update it into knowledge
class Monitor(object):
  def __init__(self, knowledge,vehicle):
    self.vehicle = vehicle
    self.knowledge = knowledge
    weak_self = weakref.ref(self)
    
    self.knowledge.update_data('location', self.vehicle.get_transform().location)
    self.knowledge.update_data('rotation', self.vehicle.get_transform().rotation)
    self.knowledge.update_data('target_speed', 30)

    world = self.vehicle.get_world()
    bp = world.get_blueprint_library().find('sensor.other.lane_invasion')
    self.lane_detector = world.spawn_actor(bp, carla.Transform(), attach_to=self.vehicle)
    self.lane_detector.listen(lambda event: Monitor._on_invasion(weak_self, event))

    lidar_bp = world.get_blueprint_library().find('sensor.lidar.ray_cast_semantic')
    lidar_bp.set_attribute('channels', '16')
    lidar_bp.set_attribute('range', '15')
    lidar_bp.set_attribute('rotation_frequency', '20')
    lidar_bp.set_attribute('points_per_second', '100000')
    lidar_bp.set_attribute('upper_fov', '2')
    lidar_bp.set_attribute('lower_fov', '-25')
    lidar_transform = carla.Transform(carla.Location(x=0, z=2.5))
    self.lidar = world.spawn_actor(lidar_bp, lidar_transform, attach_to=self.vehicle)
    self.lidar.listen(lambda lidar_data: Monitor._on_lidar(weak_self, lidar_data))

  #Function that is called at time intervals to update ai-state
  def update(self, time_elapsed):
    self.knowledge.update_data('location', self.vehicle.get_transform().location)
    self.knowledge.update_data('rotation', self.vehicle.get_transform().rotation)

    if self.vehicle.is_at_traffic_light():
      light = self.vehicle.get_traffic_light()
      self.knowledge.update_data('at_lights', True)
      self.knowledge.update_data('light_state', light.get_state())
    else:
      self.knowledge.update_data('at_lights', False)

  @staticmethod
  def _on_invasion(weak_self, event):
    self = weak_self()
    if not self:
      return
    self.knowledge.update_data('lane_invasion',event.crossed_lane_markings)

  @staticmethod
  def _on_lidar(weak_self, data):
    self = weak_self()
    if not self:
      return
    self.knowledge.update_data('lidar', data)

# Analyser is responsible for parsing all the data that the knowledge has received from Monitor and turning it into something usable
# TODO: During the update step parse the data inside knowledge into information that could be used by planner to plan the route
class Analyser(object):
  def __init__(self, knowledge):
    self.knowledge = knowledge

  #Function that is called at time intervals to update ai-state
  def update(self, time_elapsed):
    # Traffic light: stop at red or yellow
    if self.knowledge.memory.get('at_lights', False):
      state = self.knowledge.memory.get('light_state', None)
      if state == carla.TrafficLightState.Red or state == carla.TrafficLightState.Yellow:
        self.knowledge.update_data('target_speed', 0)
      else:
        self.knowledge.update_data('target_speed', 30)
    else:
      self.knowledge.update_data('target_speed', 30)

    if 'lidar' not in self.knowledge.memory:
      return

    lidar_data = self.knowledge.retrieve_data('lidar')
    danger = False

    for detection in lidar_data:
      # Only react to vehicles (semantic tag 10), ignore poles, buildings, etc.
      if detection.object_tag != 10:
        continue

      x = detection.point.x
      y = detection.point.y
      dist_2d = math.sqrt(x * x + y * y)

      # Vehicle within 10m and not far behind
      if dist_2d < 10.0 and x > -3.0:
        danger = True
        self.knowledge.update_data('obstacle_side', 1.0 if y > 0 else -1.0)
        break

    if danger:
      self.knowledge.update_status(Status.HEALING)
    elif self.knowledge.get_status() == Status.HEALING:
      self.knowledge.update_status(Status.DRIVING)
