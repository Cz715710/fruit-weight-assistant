import json
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
    import camera_tools as camera
except ModuleNotFoundError:
    cv2 = None


@unittest.skipUnless(cv2 is not None and hasattr(cv2, "aruco"), "requires OpenCV-contrib with NumPy")
class CameraToolTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.identity = {"device_id":"synthetic", "lens_id":"wide", "capture_mode":"640x480-no-crop"}
        self.matrix = np.float64([[685,0,317],[0,710,235],[0,0,1]])

    def poses(self):
        board = {"columns":7, "rows":5, "square_mm":20}
        grid = np.zeros((35,3), np.float32)
        grid[:,:2] = np.mgrid[:7,:5].T.reshape(-1,2)*20
        views = []
        for index, rot in enumerate([(0.1,-.2,0),(-.3,.03,.15),(.12,.38,-.14),(.4,-.35,.2),
                                     (-.15,-.38,-.22),(.32,.28,-.1),(-.22,.26,.27)]):
            t = np.float64([-55 + 5*index,-40 + 3*index,410 + 14*index])
            r = np.asarray(rot)
            points = cv2.projectPoints(grid,r,t,self.matrix,None)[0].reshape(-1,2)
            view = {"id":str(index),"split":"validation" if index == 6 else "fit","corners":points.tolist()}
            if index == 6:
                source = np.kron((np.indices((6,8)).sum(0)%2).astype(np.uint8)*255,
                                 np.ones((40,40),np.uint8))
                world = np.float32([[-20,-20,0],[140,-20,0],[140,100,0],[-20,100,0]])
                dst = cv2.projectPoints(world,r,t,self.matrix,None)[0].reshape(4,2)
                mat = cv2.getPerspectiveTransform(np.float32([[0,0],[320,0],[320,240],[0,240]]),dst)
                photo = cv2.warpPerspective(source,mat,(640,480),borderValue=180)
                cv2.imencode(".png", photo)[1].tofile(str(self.root/"留出.png"))
                view.pop("corners")
                view["path"] = "留出.png"
            views.append(view)
        return {**self.identity,"image_size":[640,480],"board":board,"views":views}

    def test_heldout_bitmap_and_numeric_corners(self):
        profile = camera.calibrate(self.poses(),self.root)
        self.assertEqual(profile["status"],"evaluated_on_held_out_views")
        self.assertEqual((len(profile["fit_views"]),len(profile["heldout_views"])), (6,1))
        self.assertLess(profile["fit_rmse_px"], .002)
        self.assertLess(profile["heldout_reprojection_rmse_px"], .6)
        self.assertAlmostEqual(profile["camera_matrix"][0][0],685,delta=1)
        for ident, size in [(dict(self.identity,lens_id="tele"),(640,480)),
                            (self.identity,(320,240)),(dict(self.identity,capture_mode="cropped"),(640,480))]:
            with self.assertRaises(ValueError):
                camera.require_profile(profile,ident,size)

    def test_no_leakage_or_mixed_lens(self):
        doc = self.poses()
        doc["views"][-1] = dict(doc["views"][0], id="clone", split="validation")
        with self.assertRaisesRegex(ValueError,"重复角点"):
            camera.calibrate(doc,self.root)
        doc["views"][1]["lens_id"]="tele"
        with self.assertRaisesRegex(ValueError,"不同设备"):
            camera.calibrate(doc,self.root)

    def marker_image(self, size=200):
        image = np.full((480,640),255,np.uint8)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image[50:50+size,80:80+size] = cv2.aruco.generateImageMarker(d,7,size)
        return image

    def test_true_marker_detection_and_plane_units(self):
        image = self.marker_image()
        result = camera.detect_markers(image,80,7)
        m, = result["markers"]
        self.assertEqual(m["marker_id"],7)
        self.assertAlmostEqual(camera.planar_distance(m,[[290,270],[390,270]]),40,delta=.3)
        self.assertEqual(camera.detect_markers(image,80,9)["status"],"marker_not_found")
        with self.assertRaises(ValueError):
            camera.detect_markers(image,0,7)

    def test_cross_lens_independent_mm_comparison(self):
        cases=[]
        for lens,pixels,px_line in [("wide",200,100),("tele",140,70)]:
            identity = dict(self.identity,lens_id=lens)
            profile={**identity,"image_size":[640,480],"camera_matrix":self.matrix.tolist(),"distortion":[0]*5}
            (self.root/(lens+".json")).write_text(json.dumps(profile))
            cv2.imencode(".png",self.marker_image(pixels))[1].tofile(str(self.root/(lens+".png")))
            cases.append({**identity,"id":lens,"profile":lens+".json","image":lens+".png",
                          "marker_id":7,"side_mm":80,"points":[[300,280],[300+px_line,280]],"known_distance_mm":40})
        out=camera.compare({"cases":cases},self.root)
        self.assertEqual(len(out["by_capture"]),2)
        self.assertTrue(all(row["mae_mm"]<.3 for row in out["by_capture"]))

    def test_video_and_imu_timestamps_real_decode(self):
        path=self.root/"clip.avi"
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(160,120))
        self.assertTrue(writer.isOpened())
        tile=(np.indices((120,160)).sum(0)//7%2).astype(np.uint8)*255
        for n in range(18):
            gray=np.roll(tile,n*3,axis=1)
            writer.write(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
        writer.release()
        imu=self.root/"imu.csv"
        imu.write_text("timestamp_ms,ax,ay,az\n"+"".join("%s,0,0,9.8\n"%(10000+i*100) for i in range(12)))
        result=camera.video_frames(path,max_frames=4,interval_ms=100,min_difference=.02,
                                   imu_path=imu,offset_ms=10000,tolerance_ms=10,frames_dir=self.root/"frames")
        self.assertEqual(result["decoded_frames"],18)
        self.assertGreaterEqual(len(result["selected"]),2)
        self.assertEqual(result["depth_status"],"unavailable_no_device_depth_stream")
        self.assertEqual(result["selected"][0]["imu_status"],"matched")
        self.assertEqual(result["selected"][-1]["imu_status"],"out_of_tolerance")
        self.assertTrue(all((self.root/"frames"/f["file"]).is_file() for f in result["selected"]))
        self.assertTrue(all(f["imu_status"]=="clock_offset_missing" for f in
                            camera.video_frames(path,imu_path=imu)["selected"]))
        self.assertEqual(camera.video_frames(path,min_sharpness=1e12)["selected"],[])


if __name__ == "__main__":
    unittest.main()
