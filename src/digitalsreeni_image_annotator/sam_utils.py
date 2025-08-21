import numpy as np
from PyQt5.QtGui import QImage, QColor
from ultralytics import SAM
import os
# if using Apple MPS, fall back to CPU for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import torch
# import matplotlib.pyplot as plt
# from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import hydra
from hydra.core.global_hydra import GlobalHydra
import os

GlobalHydra.instance().clear()
hydra.initialize(config_path="../configs")

class SAMUtils:
    @hydra.main(config_name="sam2.1_hiera_b+.yaml", version_base=None)
    def __init__(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        print(f"using device: {device}")

        self.sam2_checkpoint = "sam2.1_hiera_base_plus.pt"
        self.model_cfg = "sam2.1_hiera_b+.yaml"
        sam2_model = build_sam2(self.model_cfg, self.sam2_checkpoint, device=device)
        self.predictor = SAM2ImagePredictor(sam2_model)

        self.sam_models = {
            "SAM 2 tiny": "sam2_t.pt",
            "SAM 2 small": "sam2_s.pt",
            "SAM 2 base": "sam2_b.pt",
            "SAM 2 large": "sam2_l.pt"
        }
        self.current_sam_model = None
        self.sam_model = None

    def change_sam_model(self, model_name):
        if model_name != "Pick a SAM Model":
            self.current_sam_model = model_name
            self.sam_model = SAM(self.sam_models[self.current_sam_model])
            print(f"Changed SAM model to: {model_name}")
        else:
            self.current_sam_model = None
            self.sam_model = None
            print("SAM model unset")

    def qimage_to_numpy(self, qimage):
        width = qimage.width()
        height = qimage.height()
        fmt = qimage.format()

        if fmt == QImage.Format_Grayscale16:
            buffer = qimage.constBits().asarray(height * width * 2)
            image = np.frombuffer(buffer, dtype=np.uint16).reshape((height, width))
            image_8bit = self.normalize_16bit_to_8bit(image)
            return np.stack((image_8bit,) * 3, axis=-1)
        
        elif fmt == QImage.Format_RGB16:
            buffer = qimage.constBits().asarray(height * width * 2)
            image = np.frombuffer(buffer, dtype=np.uint16).reshape((height, width))
            image_8bit = self.normalize_16bit_to_8bit(image)
            return np.stack((image_8bit,) * 3, axis=-1)

        elif fmt == QImage.Format_Grayscale8:
            buffer = qimage.constBits().asarray(height * width)
            image = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width))
            return np.stack((image,) * 3, axis=-1)
        
        elif fmt in [QImage.Format_RGB32, QImage.Format_ARGB32, QImage.Format_ARGB32_Premultiplied]:
            buffer = qimage.constBits().asarray(height * width * 4)
            image = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 4))
            return image[:, :, :3]
        
        elif fmt == QImage.Format_RGB888:
            buffer = qimage.constBits().asarray(height * width * 3)
            image = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 3))
            return image
        
        elif fmt == QImage.Format_Indexed8:
            buffer = qimage.constBits().asarray(height * width)
            image = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width))
            color_table = qimage.colorTable()
            rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
            for y in range(height):
                for x in range(width):
                    rgb_image[y, x] = QColor(color_table[image[y, x]]).getRgb()[:3]
            return rgb_image
        
        else:
            converted_image = qimage.convertToFormat(QImage.Format_RGB32)
            buffer = converted_image.constBits().asarray(height * width * 4)
            image = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 4))
            return image[:, :, :3]

    def normalize_16bit_to_8bit(self, array):
        return ((array - array.min()) / (array.max() - array.min()) * 255).astype(np.uint8)

    def apply_sam_prediction(self, image, bbox):
        try:
            image_np = self.qimage_to_numpy(image)
            # results = self.sam_model(image_np, bboxes=[bbox])
            # mask = results[0].masks.data[0].cpu().numpy()


            #SAM 2
            self.predictor.set_image(image_np)
            #Points are input to the model in (x,y) format and come with labels 1 (foreground point)
            # or 0 (background point). Multiple points can be input; 
            #here we use only one. The chosen point will be shown as a star on the image.
            # input_point = np.array([[500, 375]])
            # input_label = np.array([1])

            input_box = np.array(bbox)
            masks, scores, logits = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box[None, :],
                multimask_output=True,
            )
            sorted_ind = np.argsort(scores)[::-1]
            masks = masks[sorted_ind]
            scores = scores[sorted_ind]
            logits = logits[sorted_ind]

            mask = masks[0]
            score =  scores[0]

            if mask is not None:
                print(f"Mask shape: {mask.shape}, Mask sum: {mask.sum()}")
                contours = self.mask_to_polygon(mask)
                print(f"Contours generated: {len(contours)} contour(s)")

                if not contours:
                    print("No valid contours found")
                    return None

                prediction = {
                    "segmentation": contours[0],
                    "score": score
                }

                # prediction = {
                #     "segmentation": contours[0],
                #     "score": float(results[0].boxes.conf[0])
                # }
                return prediction
            else:
                print("Failed to generate mask")
                return None
        except Exception as e:
            print(f"Error in applying SAM prediction: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def mask_to_polygon(self, mask):
        import cv2
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = []
        for contour in contours:
            if cv2.contourArea(contour) > 10:
                polygon = contour.flatten().tolist()
                if len(polygon) >= 6:
                    polygons.append(polygon)
        print(f"Generated {len(polygons)} valid polygons")
        return polygons