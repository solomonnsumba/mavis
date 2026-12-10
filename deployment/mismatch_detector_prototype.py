import cv2
import time
import RPi.GPIO as GPIO
from ultralytics import RTDETR

# --- GPIO Setup ---
BUZZER_PIN = 18
BUTTON_PIN = 23  # Use the working GPIO pin from your test

GPIO.setmode(GPIO.BCM)
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)  # <- Corrected here
GPIO.output(BUZZER_PIN, GPIO.LOW)

# --- Load the RTDETR Model ---
model = RTDETR("/home/pi/inference_files/yolov11-tenclasses.pt")

# --- Load the Image ---
image_path = "/home/pi/inference_files/GX012571_0425.png"
image = cv2.imread(image_path)
if image is None:
    print("❌ Image not found or unreadable.")
    GPIO.cleanup()
    exit()

# --- MAIN LOOP ---
try:
    while True:
        print("\n🧠 Running detection...")
        results = model(image)

        # --- Extract vial/syringe labels ---
        vial_labels = []
        syringe_labels = []

        for box in results[0].boxes:
            class_id = int(box.cls)

            if class_id not in model.names:
                print(f"⚠️ Skipping invalid class ID: {class_id}")
                continue

            class_name = model.names[class_id].lower().strip()

            if "vial" in class_name:
                vial_labels.append(class_name.replace("_vial_label", "").strip())
            elif "syringe" in class_name:
                syringe_labels.append(class_name.replace("_syringe_label", "").strip())


        print("Detected vial labels:", vial_labels)
        print("Detected syringe labels:", syringe_labels)

        # --- Check for Mismatch ---
        mismatch_detected = False
        for vial_label in vial_labels:
            for syringe_label in syringe_labels:
                if vial_label != syringe_label:
                    print(f"⚠️ MISMATCH: '{vial_label}' vs '{syringe_label}'")
                    mismatch_detected = True

        # --- Buzzer Alert Until Button Press ---
        if mismatch_detected:
            print("⚠️ Mismatch detected! Buzzer sounding... waiting for button press to continue.")
            while True:
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                time.sleep(0.5)
                GPIO.output(BUZZER_PIN, GPIO.LOW)
                time.sleep(0.5)
                if GPIO.input(BUTTON_PIN) == GPIO.LOW:  # <- Corrected logic
                    print("🛑 Button pressed. Buzzer stopped.")
                    break
        else:
            print("✅ No mismatch detected. Proceeding...")

        # Show annotated image
        annotated = results[0].plot()
        cv2.imshow("Detection Result", annotated)
        print("📷 Showing annotated image. Press 'q' to exit or wait to recheck...")
        key = cv2.waitKey(2000)
        if key == ord('q'):
            print("🚪 Exit requested. Cleaning up.")
            break

except KeyboardInterrupt:
    print("🛑 Script interrupted manually.")
finally:
    GPIO.output(BUZZER_PIN, GPIO.LOW)
    GPIO.cleanup()
    cv2.destroyAllWindows()
