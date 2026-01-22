import os
import cv2
import numpy as np

try:
    import insightface
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("InsightFace not available.")

class NeuralSwapper:
    def __init__(self):
        self.available = INSIGHTFACE_AVAILABLE
        self.app = None
        self.swapper = None
        
        if self.available:
            # Initialize FaceAnalysis (Detection)
            try:
                # Check for CUDA availability in ONNX Runtime
                import onnxruntime as ort
                providers = ort.get_available_providers()
                if 'CUDAExecutionProvider' in providers:
                    print("INFO: CUDA Acceleration available for Neural Swapper.")
                    ctx_id = 0 # 0 for GPU
                    provider_list = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                else:
                    print("WARNING: CUDA not found in ONNX providers. Using CPU.")
                    ctx_id = -1 # -1 for CPU
                    provider_list = ['CPUExecutionProvider']

                self.app = FaceAnalysis(name='buffalo_l', providers=provider_list)
                self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
                
                # Load Inswapper Model
                model_path = os.path.join(os.path.dirname(__file__), "inswapper_128.onnx")
                if os.path.exists(model_path):
                    self.swapper = insightface.model_zoo.get_model(model_path, providers=provider_list)
                else:
                    print("Inswapper model not found at", model_path)
                    self.swapper = None
            except Exception as e:
                print(f"Neural Init Failed: {e}")
                self.available = False

    def swap(self, source_img, target_img):
        if not self.available or not self.swapper:
            return None # Fallback indicator

        try:
            # Detect faces
            source_faces = self.app.get(source_img)
            target_faces = self.app.get(target_img)
            
            if not source_faces or not target_faces:
                return target_img # No faces found
            
            # Use largest faces
            source_face = sorted(source_faces, key=lambda x: x.bbox[2]*x.bbox[3])[-1]
            target_face = sorted(target_faces, key=lambda x: x.bbox[2]*x.bbox[3])[-1]
            
            # Swap
            # InsightFace swapper.get(target_img, target_face, source_face, paste_back=True)
            res = self.swapper.get(target_img, target_face, source_face, paste_back=True)
            return res
            
        except Exception as e:
            print(f"Neural Swap Error: {e}")
            return None
