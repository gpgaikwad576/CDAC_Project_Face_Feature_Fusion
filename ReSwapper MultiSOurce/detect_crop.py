#%%
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import matplotlib.pyplot as plt
#%%
def detect_and_crop_local(cv2_img, model_path='blaze_face_short_range.tflite'):

    base_options = python.BaseOptions(model_asset_path=model_path)
    # creates the GENERAL LOGIC (eg. where to find the file)
    options = vision.FaceDetectorOptions(base_options=base_options)
    # this line creates a CONFIGURATION OBJECT(a container used to pass on a case of settings in one go).
    # we could also pass minimum confidence level required for face detection
    # handles task logic

    with vision.FaceDetector.create_from_options(options) as detector:
    # creation of actual ai engine
    # why to use with here???
    # once the task is finished, it ensures that the gpu is cleared up

        # converting bgr to rgb - the format supported by mediapipe
        rgb_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)

        #creating a mediapipe image object from the rgb_image
        #mediapipe does not directly work on python arrays
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

        detection_result = detector.detect(mp_image)
        # detection_result object contains the coordinate of every face it found

        # if not detection_result.detections:
        #     print("No face detected.")
        #     return None

        # Bounding Box to enclsoe the face in line with the detection_result co-ordinates
        bbox = detection_result.detections[0].bounding_box
        x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

        #crop
        ih, iw, _ = cv2_img.shape
        x_min, y_min = max(0, x), max(0, y)
        x_max, y_max = min(iw, x + w), min(ih, y + h)

        face_crop = cv2_img[y_min:y_max, x_min:x_max]

        # resize to 112x112 - the size supported by arcface for its input
        return cv2.resize(face_crop, (112, 112), interpolation=cv2.INTER_AREA)
#%% md
# the code beneath is only for testing. this wont be there in the final file
#%%
img = cv2.imread('person/img_3.jpg')
face = detect_and_crop_local(img)
plt.imshow(face)