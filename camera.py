import logging
import time
import cv2
from picamera2 import Picamera2
from typing import Dict,Tuple

class IndustrialCamera:
	def __init__(self,config:dict):
		self.logger = logging.getLogger(self.__class__.__name__)
		self.config = config
		self.camera = None
		self._validate_config()
		
		try:
			self.camera = Picamera2()
			self._configure_camera()
			self.logger.info("Camera initialized sucessfully")
		except Exception as e:
			self.logger.error("Camera initialization failed")
			self._handle_dependencies(e)
			raise
	def _validate_config(self):
		if not isinstance(self.config.get("resolution"),tuple) or len(self.config["resolution"])!=2:
			raise ValueError("Resolution must be a tuple (width,height)")
		if not isinstance(self.config.get("framerate"),int):
			raise TypeError("Framerate must be an integer")
		self.logger.debug("Configuration validation passed")
	def _configure_camera(self):

		try:
			video_config = self.camera.create_video_configuration(
				main={
					"size":self.config["resolution"],
					"format":"RGB888"
				},
				controls={
					"FrameRate":self.config["framerate"]
				}
			)
			self.camera.configure(video_config)
		except OSError as e:
			self.logger.critical("Hardware communication failure")
			raise RuntimeError("Camera hardware not detected") from e
	def _handle_dependencies(self,error:Exception):
		if "libcamera" in str(error):
			self.logger.error("Missing critical dependencies. Install with:")
			self.logger.error("sudo apt install python3-libcamera python3-libcamera-apps")
		elif "No device found" in str(error):
			self.logger.error("Camera not detected. Check:")
			self.logger.error("1.CSI cable connection")
			self.logger.error("2.raspi-config camera enablement")
			self.logger.error("3./boot/config.txt camera overlay")
	def start_acquisition(self):
		self.camera.start()
		time.sleep(2)
		self.logger.info("Industrial imaging pipeline activated")
	def capture_frame(self) -> cv2.UMat:
		try:
			rgb_frame = self.camera.capture_array("main")
			return cv2.cvtColor(rgb_frame,cv2.COLOR_RGB2BGR)
		except Exception as e:
			self.logger.error("Frame capture failed :%s",str(e))
			raise
	def shutdown(self):
		if self.camera is not None:
			self.camera.stop()
			self.logger.info("Camera system shutdown complete")
if __name__=="__main__":
	INDUSTRIAL_CONFIG = {
		"resolution": (1640,1232),
		"framerate": 30
	}
	logging.basicConfig(
		level=logging.INFO,
		format='%(asctime)s-%(name)s-%(levelname)s-%(message)s',
		handlers=[
			logging.FileHandler("industrial_imaging.log"),
			logging.StreamHandler()
		]
	)
	camera = None
	try:
		camera = IndustrialCamera(INDUSTRIAL_CONFIG)
		camera.start_acquisition()
		sample = camera.capture_frame()
		cv2.imwrite("geological_sample.jpg",sample)
		logging.info("Sample captured successfully")
	except Exception as e:
		logging.error("Industrial imaging failure :%s",str(e))
	finally:
		if camera is not None:
			camera.shutdown()
