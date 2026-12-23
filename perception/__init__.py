"""Hand gestures, relative depth and feature matching from a camera or a recording, on the CPU.

capture -> inference -> gestures -> temporal -> overlay. Each step has its own module and knows only the data types
of the step before it. ``replay`` runs the chain without a camera.
"""

__version__ = "2.1.0"
