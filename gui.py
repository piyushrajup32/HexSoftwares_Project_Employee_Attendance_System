import tkinter as tk
import subprocess
import sys

# =========================
# MAIN WINDOW
# =========================

root = tk.Tk()

root.title(
    "AI Employee Attendance System"
)

root.geometry("500x400")

root.configure(bg="#f0f0f0")

# =========================
# FUNCTIONS
# =========================
def register_employee():

    subprocess.run([
        sys.executable,
        "register.py"
    ])


def train_model():

    subprocess.run([
        sys.executable,
        "train_model.py"
    ])


def start_attendance():

    subprocess.run([
        sys.executable,
        "attendance.py"
    ])

# =========================
# TITLE
# =========================

title = tk.Label(
    root,
    text="AI Employee Attendance System",
    font=("Arial", 18, "bold"),
    bg="#f0f0f0",
    fg="black"
)

title.pack(pady=25)

# =========================
# REGISTER BUTTON
# =========================

btn1 = tk.Button(
    root,
    text="Register Employee",
    width=25,
    height=2,
    bg="#4CAF50",
    fg="white",
    font=("Arial", 12),
    command=register_employee
)

btn1.pack(pady=10)

# =========================
# TRAIN BUTTON
# =========================

btn2 = tk.Button(
    root,
    text="Train AI Model",
    width=25,
    height=2,
    bg="#2196F3",
    fg="white",
    font=("Arial", 12),
    command=train_model
)

btn2.pack(pady=10)

# =========================
# ATTENDANCE BUTTON
# =========================

btn3 = tk.Button(
    root,
    text="Start Attendance",
    width=25,
    height=2,
    bg="#FF5722",
    fg="white",
    font=("Arial", 12),
    command=start_attendance
)

btn3.pack(pady=10)

# =========================
# EXIT BUTTON
# =========================

btn4 = tk.Button(
    root,
    text="Exit",
    width=25,
    height=2,
    bg="black",
    fg="white",
    font=("Arial", 12),
    command=root.destroy
)

btn4.pack(pady=20)

# =========================
# RUN GUI
# =========================

root.mainloop()