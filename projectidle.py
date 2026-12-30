import os
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import openpyxl
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ==========================================================
# 1. MACHINE LEARNING MODEL SETUP
# ==========================================================
# Demo training data is generated for this mini-project.
# Features: study hours, attendance, previous marks, assignments.
# This is an educational demonstration, NOT a real student
# assessment tool. Predictions are approximate.
rng = np.random.default_rng(42)
n_samples = 600

study_hours = rng.uniform(0, 10, n_samples)
attendance = rng.uniform(30, 100, n_samples)
previous_marks = rng.uniform(0, 100, n_samples)
assignment_score = rng.uniform(0, 100, n_samples)

# Create illustrative pass/fail labels with some variation.
score = (
    4.0 * study_hours
    + 0.25 * attendance
    + 0.30 * previous_marks
    + 0.20 * assignment_score
    + rng.normal(0, 8, n_samples)
)
y = (score >= 48).astype(int)  # 1 = Pass, 0 = Fail

X = np.column_stack(
    [study_hours, attendance, previous_marks, assignment_score]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=120, random_state=42)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test)) * 100

# ==========================================================
# 2. EXCEL SETUP
# ==========================================================
EXCEL_FILE = "student_pass_fail_predictions.xlsx"
HEADERS = [
    "Student Name",
    "Study Hours Per Day",
    "Attendance Percentage",
    "Previous Marks",
    "Assignment Score",
    "Prediction",
    "Pass Probability (%)",
]

def init_excel():
    if not os.path.exists(EXCEL_FILE):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Prediction History"
        ws.append(HEADERS)
        wb.save(EXCEL_FILE)

init_excel()

# ==========================================================
# 3. TKINTER GUI APPLICATION
# ==========================================================
class StudentPredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Student Pass or Fail Prediction System")
        self.root.geometry("650x570")
        self.root.configure(bg="#f4f6f9")
        self.current_prediction = None
        self.current_probability = None

        title = tk.Label(
            root,
            text="Student Pass or Fail Prediction System",
            font=("Arial", 17, "bold"),
            bg="#2c3e50",
            fg="white",
            pady=12,
        )
        title.pack(fill="x")

        tk.Label(
            root,
            text=f"Model test accuracy: {accuracy:.2f}% (Random Forest)",
            font=("Arial", 9, "italic"),
            bg="#f4f6f9",
            fg="#555",
        ).pack(pady=(7, 3))

        tk.Label(
            root,
            text="Educational demo only — not for official academic decisions.",
            font=("Arial", 9),
            bg="#f4f6f9",
            fg="#9b2c2c",
        ).pack(pady=(0, 8))

        form = tk.Frame(root, bg="#f4f6f9")
        form.pack(pady=5, padx=25)

        self.fields = [
            ("Student Name:", "e.g., Rahul Sharma"),
            ("Study Hours Per Day (0 - 10):", "e.g., 5"),
            ("Attendance Percentage (0 - 100):", "e.g., 85"),
            ("Previous Marks (0 - 100):", "e.g., 65"),
            ("Assignment Score (0 - 100):", "e.g., 70"),
        ]
        self.entries = {}

        for idx, (label_text, placeholder) in enumerate(self.fields):
            tk.Label(
                form,
                text=label_text,
                font=("Arial", 10),
                bg="#f4f6f9",
                anchor="w",
            ).grid(row=idx, column=0, sticky="w", pady=8, padx=(0, 14))

            entry = tk.Entry(form, font=("Arial", 10), width=25)
            entry.grid(row=idx, column=1, pady=8)
            entry.insert(0, "")
            self.entries[label_text] = entry

        buttons = tk.Frame(root, bg="#f4f6f9")
        buttons.pack(pady=14)

        tk.Button(
            buttons,
            text="Predict",
            font=("Arial", 10, "bold"),
            bg="#27ae60",
            fg="white",
            width=13,
            command=self.predict,
        ).grid(row=0, column=0, padx=8)

        tk.Button(
            buttons,
            text="Clear",
            font=("Arial", 10, "bold"),
            bg="#e74c3c",
            fg="white",
            width=13,
            command=self.clear_fields,
        ).grid(row=0, column=1, padx=8)

        self.result_var = tk.StringVar(
            value="Prediction: Enter details and click Predict"
        )
        tk.Label(
            root,
            textvariable=self.result_var,
            font=("Arial", 12, "bold"),
            bg="#ecf0f1",
            fg="#2c3e50",
            width=58,
            height=3,
            relief="groove",
        ).pack(pady=8, padx=15)

        excel_buttons = tk.Frame(root, bg="#f4f6f9")
        excel_buttons.pack(pady=10)

        tk.Button(
            excel_buttons,
            text="Save to Excel",
            font=("Arial", 10, "bold"),
            bg="#2980b9",
            fg="white",
            width=16,
            command=self.save_to_excel,
        ).grid(row=0, column=0, padx=8)

        tk.Button(
            excel_buttons,
            text="View Previous Records",
            font=("Arial", 10, "bold"),
            bg="#8e44ad",
            fg="white",
            width=20,
            command=self.view_history,
        ).grid(row=0, column=1, padx=8)

    def get_input_values(self):
        name = self.entries["Student Name:"].get().strip()
        if not name:
            raise ValueError("Please enter the student name.")

        values = []
        for label_text, _ in self.fields[1:]:
            value = float(self.entries[label_text].get().strip())
            values.append(value)

        study, attendance_value, previous, assignment = values
        if not 0 <= study <= 10:
            raise ValueError("Study hours must be between 0 and 10.")
        for label, value in [
            ("Attendance", attendance_value),
            ("Previous marks", previous),
            ("Assignment score", assignment),
        ]:
            if not 0 <= value <= 100:
                raise ValueError(f"{label} must be between 0 and 100.")

        return name, values

    def predict(self):
        try:
            name, values = self.get_input_values()
            prediction = int(model.predict([values])[0])
            probabilities = model.predict_proba([values])[0]
            pass_probability = float(probabilities[1] * 100)

            if prediction == 1:
                self.current_prediction = "Pass"
            else:
                self.current_prediction = "Fail"

            self.current_probability = pass_probability
            self.result_var.set(
                f"Prediction: {self.current_prediction}  |  "
                f"Estimated pass probability: {pass_probability:.1f}%"
            )
        except ValueError as error:
            messagebox.showerror("Input Error", str(error))

    def clear_fields(self):
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        self.current_prediction = None
        self.current_probability = None
        self.result_var.set("Prediction: Enter details and click Predict")

    def save_to_excel(self):
        if self.current_prediction is None:
            messagebox.showwarning(
                "No Prediction", "Please run a prediction before saving."
            )
            return

        try:
            name, values = self.get_input_values()
            row = [name] + values + [
                self.current_prediction,
                round(self.current_probability, 2),
            ]

            wb = openpyxl.load_workbook(EXCEL_FILE)
            ws = wb["Prediction History"]
            ws.append(row)
            wb.save(EXCEL_FILE)

            messagebox.showinfo(
                "Success", f"Record for {name} saved to Excel successfully!"
            )
        except (ValueError, OSError, PermissionError) as error:
            messagebox.showerror("Save Error", str(error))

    def view_history(self):
        if not os.path.exists(EXCEL_FILE):
            messagebox.showinfo("No Records", "No prediction history found.")
            return

        wb = openpyxl.load_workbook(EXCEL_FILE, data_only=True)
        ws = wb["Prediction History"]
        rows = list(ws.iter_rows(values_only=True))

        history = tk.Toplevel(self.root)
        history.title("Previous Student Prediction Records")
        history.geometry("950x380")

        if len(rows) <= 1:
            tk.Label(
                history,
                text="No records saved yet.",
                font=("Arial", 12),
            ).pack(pady=50)
            return

        frame = tk.Frame(history)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        tree = ttk.Treeview(frame, columns=HEADERS, show="headings")
        for column in HEADERS:
            tree.heading(column, text=column)
            tree.column(column, width=125, anchor="center")

        scrollbar_y = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        scrollbar_x = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        tree.grid(row=0, column=0, sticky="nsew")
        scrollbar_y.grid(row=0, column=1, sticky="ns")
        scrollbar_x.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        for row in rows[1:]:
            tree.insert("", tk.END, values=row)


if __name__ == "__main__":
    root = tk.Tk()
    app = StudentPredictionApp(root)
    root.mainloop()
