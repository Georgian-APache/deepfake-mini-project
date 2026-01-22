import cv2
import numpy as np
import os

# MediaPipe is fully supported in this Python 3.10 environment.
USE_MEDIAPIPE = True
try:
    import mediapipe as mp
except ImportError:
    USE_MEDIAPIPE = False
    print("WARNING: MediaPipe not found. Using OpenCV fallback.")

# Attempt to import Neural Swapper
from processing.neural_swap import NeuralSwapper

class FaceSwapper:
    def __init__(self):
        self.use_mediapipe = USE_MEDIAPIPE
        
        # Initialize Neural Swapper (Best Quality)
        self.neural = NeuralSwapper()
        if self.neural.available and self.neural.swapper:
            print("INFO: Neural Face Swapper LOADED (High Quality).")
        else:
            print("INFO: Neural Face Swapper NOT loaded. Using Geometric Fallback.")
        
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        if self.use_mediapipe:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )

    def get_landmarks(self, image):
        # ... (Original MediaPipe logic kept for reference/future)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        if not results.multi_face_landmarks:
            return None
        
        height, width, _ = image.shape
        mesh_points = []
        for facial_landmarks in results.multi_face_landmarks:
            for i in range(0, 468):
                pt1 = facial_landmarks.landmark[i]
                x = int(pt1.x * width)
                y = int(pt1.y * height)
                mesh_points.append((x, y))
        return np.array(mesh_points)

    # ... (Helper methods for Delaunay would go here, kept minimal for fallback)
    # To keep file clean, we'll strip the complex unimplemented parts if not using MP
    # But for a robust file, we rewrite the swap method to branch.

    def extract_index_nparray(self, nparray):
        index = None
        for num in nparray[0]:
            index = num
            break
        return index

    def apply_affine_transform(self, src, src_tri, dst_tri, size):
        warp_mat = cv2.getAffineTransform(np.float32(src_tri), np.float32(dst_tri))
        dst = cv2.warpAffine(src, warp_mat, (size[0], size[1]), None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return dst

    def warp_triangle(self, img1, img2, t1, t2):
        r1 = cv2.boundingRect(np.float32([t1]))
        r2 = cv2.boundingRect(np.float32([t2]))
        t1_rect = []
        t2_rect = []
        t2_rect_int = []
        for i in range(0, 3):
            t1_rect.append(((t1[i][0] - r1[0]), (t1[i][1] - r1[1])))
            t2_rect.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))
            t2_rect_int.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))
        mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
        cv2.fillConvexPoly(mask, np.int32(t2_rect_int), (1.0, 1.0, 1.0), 16, 0)
        img1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
        size = (r2[2], r2[3])
        img2_rect = self.apply_affine_transform(img1_rect, t1_rect, t2_rect, size)
        img2_rect = img2_rect * mask
        img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * ((1.0, 1.0, 1.0) - mask) 
        img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] + img2_rect

    def swap_faces(self, img_source, img_target):
        # 1. Try Neural Swap (Realism)
        if self.neural.available and self.neural.swapper:
            res = self.neural.swap(img_source, img_target)
            if res is not None:
                return res
        
        # 2. Geometry Fallback
        if self.use_mediapipe:
            try:
                # Optimized MediaPipe Logic
                return self._swap_faces_mediapipe(img_source, img_target)
            except Exception as e:
                print(f"MediaPipe Error: {e}. Falling back to OpenCV.")
                return self._swap_faces_opencv(img_source, img_target)
        else:
            return self._swap_faces_opencv(img_source, img_target)

    def _swap_faces_opencv(self, src, dst):
        # Fallback: Detect faces, resize src to dst, and paste.
        src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
        
        src_faces = self.face_cascade.detectMultiScale(src_gray, 1.1, 4)
        dst_faces = self.face_cascade.detectMultiScale(dst_gray, 1.1, 4)
        
        if len(src_faces) == 0 or len(dst_faces) == 0:
            print("No faces detected in one of the images.")
            return dst

        # Take largest face
        (x, y, w, h) = max(src_faces, key=lambda b: b[2] * b[3])
        (Tx, Ty, Tw, Th) = max(dst_faces, key=lambda b: b[2] * b[3])
        
        # Crop & Resize
        src_face = src[y:y+h, x:x+w]
        src_face_resized = cv2.resize(src_face, (Tw, Th))
        
        # Cloning/Blending
        # Create a mask for Seamless Clone (ellipse for face)
        mask = np.zeros(src_face_resized.shape, dtype=src_face_resized.dtype)
        center = (Tw // 2, Th // 2)
        cv2.ellipse(mask, center, (Tw // 2, Th // 2), 0, 0, 360, (255, 255, 255), -1)
        
        output = dst.copy()
        
        # Seamless Clone
        center_loc = (Tx + Tw // 2, Ty + Th // 2)
        try:
            output = cv2.seamlessClone(src_face_resized, dst, mask, center_loc, cv2.NORMAL_CLONE)
        except:
            # Simple paste if clone fails
            output[Ty:Ty+Th, Tx:Tx+Tw] = src_face_resized
            
        return output

    def correct_colors(self, img_source, img_target, landmarks_target):
        # Color Transfer using Mean/Std in Lab Space
        # 1. Get mask of target face
        h, w = img_target.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(landmarks_target), 255)
        
        # 2. Extract ROI
        r = cv2.boundingRect(mask)
        # Ensure ROI is valid
        y1, y2 = max(0, r[1]), min(h, r[1]+r[3])
        x1, x2 = max(0, r[0]), min(w, r[0]+r[2])
        
        t_roi = img_target[y1:y2, x1:x2]
        s_roi = img_source[y1:y2, x1:x2] # Source is already warped to this shape? No, this is before warp.
        # Actually, we should apply correction to the WARPED source face against the TARGET face.
        # But we only have the warped face later.
        # Let's define a method to apply to the generated face patch.
        return img_source

    def match_histograms(self, source, target):
        """
        Adjusts the source color distribution to match the target.
        """
        # Convert to LAB
        s_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
        t_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
        
        # Calculate stats
        s_mean, s_std = s_lab.mean(), s_lab.std()
        t_mean, t_std = t_lab.mean(), t_lab.std()
        
        # Apply transfer (Reinhard Color Transfer simplified)
        # We should do channel-wise
        res_lab = s_lab.copy()
        for i in range(3):
            s_chan = s_lab[:,:,i]
            t_chan = t_lab[:,:,i]
            s_mu, s_sigma = s_chan.mean(), s_chan.std()
            t_mu, t_sigma = t_chan.mean(), t_chan.std()
            
            # Avoid division by zero
            if s_sigma == 0: s_sigma = 1e-5
            
            res_lab[:,:,i] = ((s_chan - s_mu) * (t_sigma / s_sigma)) + t_mu
            
        # Clip
        res_lab = np.clip(res_lab, 0, 255).astype(np.uint8)
        return cv2.cvtColor(res_lab, cv2.COLOR_LAB2BGR)

    def _swap_faces_mediapipe(self, img_source, img_target):
        # ... (Setup)
        img_source = img_source.copy()
        img_target = img_target.copy()
        img_target_gray = cv2.cvtColor(img_target, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(img_target_gray)
        
        landmarks_source = self.get_landmarks(img_source)
        landmarks_target = self.get_landmarks(img_target)
        
        if landmarks_source is None or landmarks_target is None:
            return img_target

        points_target = landmarks_target
        convexhull_target = cv2.convexHull(points_target)
        
        # Delaunay Triangulation
        rect = cv2.boundingRect(convexhull_target)
        subdiv = cv2.Subdiv2D(rect)
        subdiv.insert(points_target.tolist())
        triangles_target = subdiv.getTriangleList()
        triangles_target = np.array(triangles_target, dtype=np.int32)
        
        indexes_triangles = []
        for t in triangles_target:
            pt1 = (t[0], t[1])
            pt2 = (t[2], t[3])
            pt3 = (t[4], t[5])
            
            if pt1[0] < 0 or pt1[1] < 0 or pt2[0] < 0 or pt2[1] < 0 or pt3[0] < 0 or pt3[1] < 0:
                 continue

            index_pt1 = np.where((points_target == pt1).all(axis=1))
            index_pt1 = self.extract_index_nparray(index_pt1)
            index_pt2 = np.where((points_target == pt2).all(axis=1))
            index_pt2 = self.extract_index_nparray(index_pt2)
            index_pt3 = np.where((points_target == pt3).all(axis=1))
            index_pt3 = self.extract_index_nparray(index_pt3)
            
            if index_pt1 is not None and index_pt2 is not None and index_pt3 is not None:
                indexes_triangles.append([index_pt1, index_pt2, index_pt3])
        
        img_target_new_face = np.zeros_like(img_target)
        
        # Warping Triangles
        for triangle_index in indexes_triangles:
             tr1_pt1 = landmarks_source[triangle_index[0]]
             tr1_pt2 = landmarks_source[triangle_index[1]]
             tr1_pt3 = landmarks_source[triangle_index[2]]
             triangle1 = np.array([tr1_pt1, tr1_pt2, tr1_pt3], np.int32)
             
             tr2_pt1 = landmarks_target[triangle_index[0]]
             tr2_pt2 = landmarks_target[triangle_index[1]]
             tr2_pt3 = landmarks_target[triangle_index[2]]
             triangle2 = np.array([tr2_pt1, tr2_pt2, tr2_pt3], np.int32)
             
             self.warp_triangle(img_source, img_target_new_face, triangle1, triangle2)
             
        # --- COLOR CORRECTION STEP ---
        # Apply color transfer from Target ROI to the New Face Result (Warped Source)
        # We only want to correct the non-black pixels of img_target_new_face
        # But simpler: Correct the entire rect before cloning.
        
        # 1. Extract Target Face ROI for stats
        r = cv2.boundingRect(convexhull_target)
        center = ((r[0] + int(r[2] / 2), r[1] + int(r[3] / 2)))
        
        # We take a patch from target and warped source
        t_face_patch = img_target[r[1]:r[1]+r[3], r[0]:r[0]+r[2]]
        s_face_patch = img_target_new_face[r[1]:r[1]+r[3], r[0]:r[0]+r[2]]
        
        if t_face_patch.size > 0 and s_face_patch.size > 0:
            # Match Histogram: Source Patch -> Target Patch
            corrected_patch = self.match_histograms(s_face_patch, t_face_patch)
            
            # Put back corrected patch into the main image
            # Look out for black background: we only want to update non-black pixels?
            # Actually, the background is black, so color transform might affect it.
            # Mask out black pixels (0,0,0)
            gray_patch = cv2.cvtColor(s_face_patch, cv2.COLOR_BGR2GRAY)
            _, mask_patch = cv2.threshold(gray_patch, 1, 255, cv2.THRESH_BINARY)
            
            # Copy corrected pixels where mask is set
            s_face_patch_masked = cv2.bitwise_and(corrected_patch, corrected_patch, mask=mask_patch)
            
            # Replace in original (accumulate?)
            # Actually, s_face_patch is a view (slice), so updating it updates img_target_new_face? 
            # NumPy slices are views.
            # But we are doing complex copy. Let's do it safely.
            np.copyto(s_face_patch, s_face_patch_masked, where=(mask_patch[:,:,None]>0))
        
        # --- SHARPENING ---
        # Warping blurs textures. A slight sharpen kernel helps realism.
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        img_target_new_face = cv2.filter2D(img_target_new_face, -1, kernel)

        # --- CLAHE (Contrast Enhancement) ---
        # Enhance local contrast of the source patch to make features pop
        lab_s = cv2.cvtColor(img_target_new_face, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab_s)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        img_target_new_face = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        # --- SEAMLESS CLONE ---
        lines_space_mask = np.zeros_like(img_target_gray)
        cv2.fillConvexPoly(lines_space_mask, convexhull_target, 255)
        
        # Erode the mask slightly to remove edge artifacts
        kernel_erode = np.ones((5, 5), np.uint8) # 5x5 erosion
        lines_space_mask = cv2.erode(lines_space_mask, kernel_erode, iterations=2)
        
        # Soften the mask edge (Optional, but seamlessClone expects binary mask usually, 
        # however pre-eroding helps seamlessClone find a better seam inside the face).
        
        output = cv2.seamlessClone(img_target_new_face, img_target, lines_space_mask, center, cv2.NORMAL_CLONE)
        return output
