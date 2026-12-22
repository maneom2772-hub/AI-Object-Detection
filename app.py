
import os
import cv2
import time
import threading
import numpy as np

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    Response
)

from ultralytics import YOLO
from werkzeug.utils import secure_filename


# ==================================================
# 1. FLASK CONFIGURATION
# ==================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_NAME = "yolov8s-world.pt"
MODEL_PATH = os.path.join(BASE_DIR, MODEL_NAME)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "static", "uploads"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR, "static", "detections"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png", "webp"
}

# Detection settings
CONFIDENCE = 0.25
IMAGE_SIZE = 960
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 100


# ==================================================
# 2. CUSTOM OBJECT CLASSES
# ==================================================

OBJECT_CLASSES = [

    # PEOPLE
    "person",
    "human face",
    "human hand",
    "human body",

    # VEHICLES
    "motorcycle",
    "bicycle",
    "scooter",
    "car",
    "sports car",
    "truck",
    "bus",
    "school bus",
    "auto rickshaw",
    "tractor",
    "train",
    "airplane",
    "helicopter",
    "boat",
    "ship",
    "ambulance",
    "fire truck",

    # ELECTRONICS
    "mobile phone",
    "smartphone",
    "tablet",
    "laptop",
    "desktop computer",
    "computer monitor",
    "computer keyboard",
    "computer mouse",
    "television",
    "remote control",
    "calculator",
    "camera",
    "printer",
    "scanner",
    "headphones",
    "earphones",
    "speaker",
    "microphone",
    "smartwatch",
    "charger",
    "power bank",
    "electric fan",
    "air conditioner",
    "refrigerator",
    "washing machine",
    "microwave oven",
    "electric iron",

    # FOOD AND FRUITS
    "apple",
    "banana",
    "orange",
    "mango",
    "grapes",
    "watermelon",
    "pineapple",
    "coconut",
    "lemon",
    "strawberry",
    "tomato",
    "potato",
    "onion",
    "carrot",
    "cucumber",
    "bread",
    "rice",
    "egg",
    "pizza",
    "burger",
    "sandwich",
    "cake",
    "biscuit",
    "chocolate",
    "chips",
    "noodles",
    "ice cream",
    "food packet",
    "snack packet",
    "food wrapper",
    "plastic food packaging",
    "bottle of water",
    "milk carton",
    "juice box",
    "soft drink can",

    # KITCHEN OBJECTS
    "plate",
    "bowl",
    "cup",
    "glass",
    "spoon",
    "fork",
    "kitchen knife",
    "cooking pot",
    "frying pan",
    "pressure cooker",
    "kettle",
    "water jug",
    "water bottle",
    "cutting board",
    "gas stove",
    "toaster",
    "rolling pin",

    # STATIONERY
    "book",
    "notebook",
    "textbook",
    "paper",
    "pen",
    "pencil",
    "eraser",
    "sharpener",
    "ruler",
    "marker",
    "highlighter",
    "crayon",
    "paintbrush",
    "scissors",
    "sunglasses",
    "glue bottle",
    "stapler",
    "paper clip",
    "folder",
    "file",
    "envelope",
    "calendar",
    "whiteboard",
    "blackboard",

    # HOUSEHOLD
    "chair",
    "table",
    "sofa",
    "bed",
    "pillow",
    "blanket",
    "mattress",
    "wardrobe",
    "cupboard",
    "drawer",
    "shelf",
    "door",
    "window",
    "curtain",
    "mirror",
    "wall clock",
    "table clock",
    "lamp",
    "light bulb",
    "ceiling fan",
    "carpet",
    "dustbin",
    "bucket",
    "mop",
    "broom",
    "umbrella",
    "key",
    "lock",
    "wallet",
    "handbag",
    "backpack",
    "suitcase",
    "basket",
    "vase",
    "candle",
    "cushion",
    "tray",

    # TOOLS
    "hammer",
    "screwdriver",
    "wrench",
    "pliers",
    "electric drill",
    "hand saw",
    "axe",
    "shovel",
    "spade",
    "ladder",
    "tape measure",
    "flashlight",
    "battery",
    "screw",
    "nail",
    "bolt",
    "wire",
    "rope",
    "chain",

    # CLOTHING
    "shirt",
    "t-shirt",
    "trousers",
    "jeans",
    "shorts",
    "jacket",
    "coat",
    "dress",
    "skirt",
    "sweater",
    "shoe",
    "sandal",
    "slipper",
    "boot",
    "sock",
    "cap",
    "hat",
    "helmet",
    "belt",
    "tie",
    "scarf",
    "gloves",
    "sunglasses",
    "eyeglasses",
    "watch",
    "ring",
    "necklace",

    # SPORTS
    "football",
    "cricket ball",
    "tennis ball",
    "basketball",
    "volleyball",
    "cricket bat",
    "tennis racket",
    "badminton racket",
    "shuttlecock",
    "skateboard",
    "chessboard",
    "dice",
    "playing cards",
    "toy car",
    "teddy bear",
    "doll",

    # ANIMALS
    "dog",
    "cat",
    "cow",
    "buffalo",
    "goat",
    "sheep",
    "horse",
    "donkey",
    "elephant",
    "lion",
    "tiger",
    "monkey",
    "deer",
    "rabbit",
    "mouse",
    "rat",
    "squirrel",
    "bear",
    "fox",
    "camel",
    "pig",
    "chicken",
    "hen",
    "duck",
    "goose",
    "pigeon",
    "crow",
    "parrot",
    "peacock",
    "eagle",
    "owl",
    "snake",
    "turtle",
    "frog",
    "fish",
    "butterfly",
    "bee",

    # NATURE
    "tree",
    "plant",
    "flower",
    "leaf",
    "grass",
    "cactus",
    "mushroom",
    "rock",
    "stone",
    "mountain",
    "cloud",
    "river",
    "lake",
    "waterfall",
    "wood log",
    "tree branch",

    # PERSONAL CARE
    "toothbrush",
    "toothpaste",
    "soap",
    "shampoo bottle",
    "comb",
    "hairbrush",
    "towel",
    "razor",
    "perfume bottle",
    "lotion bottle",
    "hair dryer",

    # MEDICAL AND SAFETY
    "first aid kit",
    "bandage",
    "medical mask",
    "stethoscope",
    "thermometer",
    "medicine bottle",
    "syringe",
    "wheelchair",
    "crutch",
    "fire extinguisher",

    # CONSTRUCTION
    "brick",
    "cement bag",
    "concrete block",
    "wood plank",
    "metal pipe",
    "water pipe",
    "tile",
    "glass panel",
    "paint bucket",
    "construction helmet",

    # PACKAGING
    "cardboard box",
    "plastic container",
    "plastic bottle",
    "glass bottle",
    "metal can",
    "tin can",
    "plastic bag",
    "shopping bag",
    "chips packet",
    "biscuit packet",
    "chocolate wrapper",
    "milk packet",
    "food container",
    "plastic wrapper",

    # MONEY AND DOCUMENTS
    "coin",
    "banknote",
    "credit card",
    "identity card",
    "passport",
    "ticket",
    "receipt",
    "newspaper",
    "magazine",
    "document",
    "keychain",

    # MUSICAL INSTRUMENTS
    "guitar",
    "piano",
    "musical keyboard",
    "drum",
    "flute",
    "violin",
    "trumpet",
    "harmonica"
]

# Remove duplicate names
OBJECT_CLASSES = list(dict.fromkeys(OBJECT_CLASSES))


# ==================================================
# 3. LOAD YOLO-WORLD MODEL
# ==================================================

print("\n========================================")
print("       LOADING YOLO-WORLD MODEL")
print("========================================")

print("Model:", MODEL_NAME)
print("First startup may download model weights.")

model = YOLO(MODEL_PATH)

print("Loading custom object classes...")

model.set_classes(OBJECT_CLASSES)

print("YOLO-World model loaded successfully!")
print("Total classes:", len(OBJECT_CLASSES))

model_lock = threading.Lock()


# ==================================================
# 4. LIVE DETECTION DATA
# ==================================================

latest_detections = []

detections_lock = threading.Lock()


# ==================================================
# 5. IMAGE VALIDATION
# ==================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==================================================
# 6. OBJECT DETECTION FUNCTION
# ==================================================

def detect_objects(frame):

    if frame is None or frame.size == 0:
        raise ValueError("Invalid image received")

    with model_lock:

        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            iou=IOU_THRESHOLD,
            max_det=MAX_DETECTIONS,
            verbose=False
        )

    result = results[0]

    detected_objects = []

    for box in result.boxes:

        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())

        name = result.names[class_id]

        x1, y1, x2, y2 = [
            int(value) for value in box.xyxy[0].tolist()
        ]

        detected_objects.append({

            "name": str(name),

            "confidence": round(
                confidence * 100, 2
            ),

            "box": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            }

        })

    annotated_frame = result.plot()

    return annotated_frame, detected_objects


# ==================================================
# 7. HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template("index.html")


# ==================================================
# 8. IMAGE UPLOAD AND DETECTION
# ==================================================

@app.route("/detect", methods=["POST"])
def detect():

    input_path = None
    output_path = None

    try:

        if "image" not in request.files:

            return jsonify({
                "success": False,
                "error": "Image file not received"
            }), 400

        file = request.files["image"]

        if not file or file.filename == "":

            return jsonify({
                "success": False,
                "error": "Please select an image"
            }), 400

        if not allowed_file(file.filename):

            return jsonify({
                "success": False,
                "error": "Only JPG, JPEG, PNG and WEBP allowed"
            }), 400

        original_name = secure_filename(file.filename)

        unique_id = str(
            int(time.time() * 1000)
        )

        unique_name = unique_id + "_" + original_name

        input_path = os.path.join(
            UPLOAD_FOLDER,
            unique_name
        )

        output_name = "detected_" + unique_id + ".jpg"

        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_name
        )

        image_bytes = file.read()

        if not image_bytes:

            return jsonify({
                "success": False,
                "error": "Uploaded image is empty"
            }), 400

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            return jsonify({
                "success": False,
                "error": "Cannot read uploaded image"
            }), 400

        # Save original image
        with open(input_path, "wb") as uploaded_file:
            uploaded_file.write(image_bytes)

        print("\nProcessing:", original_name)

        # Run detection
        annotated_image, objects = detect_objects(image)

        # Encode output
        success, encoded_image = cv2.imencode(
            ".jpg",
            annotated_image
        )

        if not success:
            raise RuntimeError("Could not encode output image")

        encoded_image.tofile(output_path)

        image_url = f"/static/detections/{output_name}"

        print("Detection completed!")
        print("Objects detected:", len(objects))

        for obj in objects:
            print(
                obj["name"],
                "-",
                obj["confidence"],
                "%"
            )

        return jsonify({

            "success": True,

            "image": image_url,

            "output": output_name,

            "filename": unique_name,

            "objects": objects,

            "count": len(objects)

        })

    except Exception as e:

        print("\nIMAGE DETECTION ERROR:", str(e))

        for path in [input_path, output_path]:

            if path and os.path.isfile(path):

                try:
                    os.remove(path)
                except OSError:
                    pass

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==================================================
# 9. DELETE IMAGE
# ==================================================

@app.route("/delete", methods=["POST"])
def delete():

    data = request.get_json(silent=True) or {}

    filename = os.path.basename(
        data.get("filename") or ""
    )

    output = os.path.basename(
        data.get("output") or ""
    )

    deleted = []

    for folder, name in [
        (UPLOAD_FOLDER, filename),
        (OUTPUT_FOLDER, output)
    ]:

        if name:

            path = os.path.join(folder, name)

            if os.path.isfile(path):

                try:
                    os.remove(path)
                    deleted.append(name)

                except OSError as e:
                    print("Delete error:", e)

    return jsonify({

        "success": True,

        "deleted": deleted

    })


# ==================================================
# 10. LIVE DETECTION API
# ==================================================

@app.route("/detections")
def get_detections():

    with detections_lock:
        objects = list(latest_detections)

    return jsonify({

        "objects": objects,

        "count": len(objects)

    })


# ==================================================
# 11. WEBCAM GENERATOR
# ==================================================

def generate_frames():

    global latest_detections

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("ERROR: Webcam could not be opened!")

        camera.release()

        return

    print("Webcam started!")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame")
                break

            try:

                annotated_frame, objects = detect_objects(frame)

                with detections_lock:
                    latest_detections = objects

                ret, buffer = cv2.imencode(
                    ".jpg",
                    annotated_frame
                )

                if not ret:
                    continue

                frame_bytes = buffer.tobytes()

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )

            except Exception as e:

                print("Live detection error:", e)

                time.sleep(0.1)

    finally:

        camera.release()

        with detections_lock:
            latest_detections = []

        print("Webcam stopped!")


# ==================================================
# 12. VIDEO ROUTE
# ==================================================

@app.route("/video")
def video():

    return Response(

        generate_frames(),

        mimetype=(
            "multipart/x-mixed-replace; boundary=frame"
        )

    )


# ==================================================
# 13. FILE SIZE ERROR
# ==================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "error": "Image too large. Maximum size is 20 MB."

    }), 413


# ==================================================
# 14. RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       AI OBJECT DETECTION SYSTEM")
    print("====================================")

    print("Model:", MODEL_NAME)
    print("Custom classes:", len(OBJECT_CLASSES))
    print("Confidence:", CONFIDENCE)
    print("Image size:", IMAGE_SIZE)
    print("Website: http://127.0.0.1:5000")

    print("====================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False,
        threaded=True
    )
