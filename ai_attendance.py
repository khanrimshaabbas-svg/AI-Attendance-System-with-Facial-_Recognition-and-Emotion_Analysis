"""
AI Attendance System (Face Recognition + Emotion Detection)
Author: Rimsha Abbas
------------------------------------------------------------
Runs in Google Colab. Uses the webcam to capture a student's photo,
recognizes the face with DeepFace (VGG-Face), detects the mood, and
saves attendance to a CSV file on Google Drive.

Before running in Colab, install the dependency in a cell:
    !pip install deepface
"""

import os
from base64 import b64decode
from datetime import datetime

import cv2
import pandas as pd
from deepface import DeepFace
from google.colab import drive
from google.colab.output import eval_js
from google.colab.patches import cv2_imshow
from IPython.display import Javascript, display

# ---------------------------------------------------------------
# 1. Mount Google Drive
# ---------------------------------------------------------------
drive.mount("/content/drive")

# ---------------------------------------------------------------
# 2. Configuration
# ---------------------------------------------------------------
BASE_DRIVE_PATH = "/content/drive/MyDrive"
FOLDER_NAME = "AI_Attendence"  # change this if your Drive folder has a different name
DB_PATH = os.path.join(BASE_DRIVE_PATH, FOLDER_NAME, "student_db")
LOG_PATH = os.path.join(BASE_DRIVE_PATH, FOLDER_NAME, "attendance_log.csv")

print(f"DB_PATH set to: {DB_PATH}")
print(f"LOG_PATH set to: {LOG_PATH}")


# ---------------------------------------------------------------
# 3. Webcam capture (runs in the browser via JavaScript)
# ---------------------------------------------------------------
def take_photo(filename="photo.jpg", quality=0.8):
    """Show a webcam preview with 'Capture Attendance' and 'Done' buttons.

    Returns (filename, 'captured'), (None, 'done') or (None, 'error').
    """
    js = Javascript(
        """
        async function takePhoto(quality) {
            const div = document.createElement('div');
            const captureButton = document.createElement('button');
            captureButton.textContent = 'Capture Attendance';
            div.appendChild(captureButton);

            const doneButton = document.createElement('button');
            doneButton.textContent = 'Done (Stop Camera)';
            div.appendChild(doneButton);

            const video = document.createElement('video');
            video.style.display = 'block';
            const stream = await navigator.mediaDevices.getUserMedia({video: true});

            document.body.appendChild(div);
            div.appendChild(video);
            video.srcObject = stream;
            await video.play();

            // Resize the output to fit the video element.
            google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);

            return new Promise((resolve) => {
                captureButton.onclick = async () => {
                    const canvas = document.createElement('canvas');
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                    canvas.getContext('2d').drawImage(video, 0, 0);
                    // Keep the stream running, just capture and return the data
                    const imageData = canvas.toDataURL('image/jpeg', quality);
                    resolve({action: 'capture', data: imageData});
                };
                doneButton.onclick = () => {
                    stream.getVideoTracks()[0].stop();
                    div.remove();
                    resolve({action: 'done', data: null});
                };
            });
        }
        """
    )
    display(js)
    result = eval_js("takePhoto({})".format(quality))

    if result["action"] == "capture" and result["data"]:
        binary = b64decode(result["data"].split(",")[1])
        with open(filename, "wb") as f:
            f.write(binary)
        return filename, "captured"
    elif result["action"] == "done":
        return None, "done"
    return None, "error"


# ---------------------------------------------------------------
# 4. Main attendance loop
# ---------------------------------------------------------------
def run_ai_attendance():
    # Check that the student database folder exists
    if not os.path.exists(DB_PATH):
        print("❌ Error: Database path not found!")
        print(f"Looked in: {DB_PATH}")
        print("\n💡 Tip: In the Drive panel (left side), right-click your folder, "
              "choose 'Copy Path' and update DB_PATH above.")
        return

    # Each sub-folder in student_db is one registered student
    registered_students = [
        d for d in os.listdir(DB_PATH)
        if os.path.isdir(os.path.join(DB_PATH, d))
    ]
    if not registered_students:
        print("⚠️ Warning: No student folders found in DB_PATH. "
              "Please add student folders with images.")
        return

    print("📸 Camera is ready. Click 'Capture Attendance' for each student, "
          "or 'Done (Stop Camera)' to finish.")

    while True:
        try:
            filename, status = take_photo()

            if status == "done":
                print("✅ Attendance session ended by user.")
                break
            elif status == "error":
                print("⚠️ Error capturing photo. Please try again.")
                continue
            elif status == "captured" and filename is None:
                print("No photo captured, but camera is still active.")
                continue

            print("🔍 AI is processing... Please wait.")
            recognized_student_name = None
            recognized_student_emotion = "N/A"

            # Face recognition
            results = DeepFace.find(
                img_path=filename,
                db_path=DB_PATH,
                enforce_detection=False,
                model_name="VGG-Face",
                distance_metric="cosine",
            )

            if len(results) > 0 and not results[0].empty:
                identity_path = results[0]["identity"][0]
                recognized_student_name = os.path.basename(os.path.dirname(identity_path))

                # Emotion analysis for the recognized face
                analysis = DeepFace.analyze(
                    img_path=filename,
                    actions=["emotion"],
                    enforce_detection=False,
                )
                recognized_student_emotion = analysis[0]["dominant_emotion"]

                print(f"✅ Recognized: {recognized_student_name}")
                print(f"🎭 Mood: {recognized_student_emotion}")
            else:
                print("❌ Face not recognized for this capture. "
                      "Marking all registered students as Absent.")

            # ---- Attendance logging ----
            now = datetime.now()
            current_date = now.strftime("%Y-%m-%d")
            current_time = now.strftime("%H:%M:%S")

            all_attendance_entries = []
            for student in registered_students:
                attendance_status = "Absent"
                mood = "N/A"
                if student == recognized_student_name:
                    attendance_status = "Present"
                    mood = recognized_student_emotion

                all_attendance_entries.append({
                    "Date": current_date,
                    "Time": current_time,
                    "Name": student,
                    "Attendance Status": attendance_status,
                    "Mood": mood,
                })

            new_attendance_df = pd.DataFrame(all_attendance_entries)

            if os.path.exists(LOG_PATH):
                existing_log_df = pd.read_csv(LOG_PATH)
                df_final = pd.concat([existing_log_df, new_attendance_df],
                                     ignore_index=True)
            else:
                df_final = new_attendance_df

            df_final.to_csv(LOG_PATH, index=False)
            print(f"✔️ Attendance log updated successfully at {LOG_PATH}")

            # ---- Display the captured image with a label ----
            img = cv2.imread(filename)
            if recognized_student_name:
                cv2.putText(
                    img,
                    f"{recognized_student_name} (Present, {recognized_student_emotion})",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
                )  # green = present
            else:
                cv2.putText(
                    img, "Unrecognized Face (All Absent)",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                )  # red = not recognized
            cv2_imshow(img)

            print("Ready for next student or click 'Done (Stop Camera)' to finish.")

        except Exception as e:
            print(f"⚠️ Error during attendance process: {e}")
            print("Attempting to continue or waiting for user input...")

    print(f"Final attendance log saved at: {LOG_PATH}")


# ---------------------------------------------------------------
# 5. View the saved attendance log
# ---------------------------------------------------------------
def show_attendance_log():
    if os.path.exists(LOG_PATH):
        attendance_df = pd.read_csv(LOG_PATH)
        print("Current Attendance Log:")
        display(attendance_df)
    else:
        print(f"The attendance log file does not exist yet: {LOG_PATH}")
        print("Please run `run_ai_attendance()` first to generate the log.")


if __name__ == "__main__":
    run_ai_attendance()
    show_attendance_log()
