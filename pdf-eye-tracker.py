"""
PDF Eye Tracking Application
A complete application for tracking eye movements while reading PDF documents.

Requirements:
pip install opencv-python numpy PyMuPDF pillow tkinter mediapipe requests

Usage:
python pdf_eye_tracker.py
"""

import os
os.environ['GLOG_minloglevel'] = '2'  # Suppress MediaPipe INFO logs

import cv2
import numpy as np
import fitz  # PyMuPDF
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import queue
from collections import deque
import time
import mediapipe as mp
import requests  # For calling the API directly
import json      # For formatting the API call


class EyeTracker:
    """Handles eye tracking using MediaPipe Face Mesh with improved pupil tracking"""
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Eye landmark indices for MediaPipe Face Mesh
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.LEFT_IRIS = [474, 475, 476, 477]
        self.RIGHT_IRIS = [469, 470, 471, 472]
        
        # For calculating relative iris position within eye
        self.LEFT_EYE_CORNERS = [263, 362]  # inner, outer
        self.RIGHT_EYE_CORNERS = [33, 133]  # inner, outer
        
    def get_eye_position(self, frame):
        """
        Extract eye position from frame using iris position relative to eye boundaries
        Returns: (x, y) normalized coordinates (0-1) or None if face not detected
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
            
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Get LEFT eye data
        left_iris_x = np.mean([face_landmarks.landmark[i].x for i in self.LEFT_IRIS])
        left_iris_y = np.mean([face_landmarks.landmark[i].y for i in self.LEFT_IRIS])
        
        # Get left eye boundaries
        left_eye_left = face_landmarks.landmark[self.LEFT_EYE_CORNERS[1]].x  # outer corner
        left_eye_right = face_landmarks.landmark[self.LEFT_EYE_CORNERS[0]].x  # inner corner
        left_eye_top = min([face_landmarks.landmark[i].y for i in self.LEFT_EYE])
        left_eye_bottom = max([face_landmarks.landmark[i].y for i in self.LEFT_EYE])
        
        # Calculate relative position of iris within eye (0 to 1)
        left_eye_width = abs(left_eye_right - left_eye_left)
        left_eye_height = abs(left_eye_bottom - left_eye_top)
        
        if left_eye_width > 0:
            left_relative_x = (left_iris_x - left_eye_left) / left_eye_width
        else:
            left_relative_x = 0.5
            
        if left_eye_height > 0:
            left_relative_y = (left_iris_y - left_eye_top) / left_eye_height
        else:
            left_relative_y = 0.5
        
        # Get RIGHT eye data
        right_iris_x = np.mean([face_landmarks.landmark[i].x for i in self.RIGHT_IRIS])
        right_iris_y = np.mean([face_landmarks.landmark[i].y for i in self.RIGHT_IRIS])
        
        # Get right eye boundaries
        right_eye_left = face_landmarks.landmark[self.RIGHT_EYE_CORNERS[0]].x  # inner corner
        right_eye_right = face_landmarks.landmark[self.RIGHT_EYE_CORNERS[1]].x  # outer corner
        right_eye_top = min([face_landmarks.landmark[i].y for i in self.RIGHT_EYE])
        right_eye_bottom = max([face_landmarks.landmark[i].y for i in self.RIGHT_EYE])
        
        # Calculate relative position of iris within eye
        right_eye_width = abs(right_eye_right - right_eye_left)
        right_eye_height = abs(right_eye_bottom - right_eye_top)
        
        if right_eye_width > 0:
            right_relative_x = (right_iris_x - right_eye_left) / right_eye_width
        else:
            right_relative_x = 0.5
            
        if right_eye_height > 0:
            right_relative_y = (right_iris_y - right_eye_top) / right_eye_height
        else:
            right_relative_y = 0.5
        
        # Average both eyes for final gaze position
        gaze_x = (left_relative_x + right_relative_x) / 2
        gaze_y = (left_relative_y + right_relative_y) / 2
        
        # Invert ONLY X axis (fix the mirroring issue)
        gaze_x = 1.0 - gaze_x
        gaze_y = 1.0 - gaze_y  # This line is UNCHANGED from your file.
        
        # All scaling and clamping is REMOVED from this class.
        # It will be handled by the main app *after* calibration.
        
        return (gaze_x, gaze_y)


class PDFEyeTrackingApp:
    """Main application for PDF reading with eye tracking"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("PDF Eye Tracking Reader")
        self.root.geometry("1200x900")
        
        # --- API Key for Summarization ---
        self.API_KEY = "AIzaSyCkBjfTSshMZ-xqA5YT2ET2rn91ECmWwsc"  # <-- PASTE YOUR KEY HERE
        if self.API_KEY != "AIzaSyCkBjfTSshMZ-xqA5YT2ET2rn91ECmWwsc":
            print("---------------------------------------------------------")
            print("--- WARNING --- API_KEY is not set for summarization.")
            print("--- The summarizer feature will be disabled. ---")
            print("---------------------------------------------------------")
            self.can_summarize = False
        else:
            self.can_summarize = True
        # --- END OF BLOCK ---
        
        # Application state
        self.pdf_document = None
        self.current_page = 0
        self.total_pages = 0
        self.pdf_image = None
        self.pdf_image_width = 0
        self.pdf_image_height = 0
        self.camera = None
        self.is_tracking = False
        self.eye_tracker = EyeTracker()
        
        # Gaze data storage
        self.gaze_history = deque(maxlen=500)
        self.heatmap_data = []
        self.current_gaze_point = None
        self.gaze_trail = deque(maxlen=20)
        
        # Smoothing buffer for stable pointer
        self.gaze_smoothing_buffer = deque(maxlen=30)  # UNCHANGED per request
        
        # Threading
        self.tracking_thread = None
        self.raw_gaze_point = None
        
        # --- NEW VARIABLES for Dwell Detection ---
        self.dwell_start_time = None
        self.last_dwell_position = None
        self.dwell_threshold_distance = 30  # Max pixels gaze can move
        self.dwell_threshold_time = 2.0   # Seconds to hold gaze
        self.clear_text_timer = None      # Timer to clear the text box

        # PDF rendering info
        self.display_ratio = 1.0  # Scale ratio of PDF to canvas
        self.pdf_zoom = 2         # Zoom level used for rendering
        # --- END OF NEW VARIABLES ---
        
        # Calibration
        self.is_calibrated = False
        self.gaze_center_x = 0.5
        self.gaze_center_y = 0.5
        self.gaze_scale_x = 1.0
        self.gaze_scale_y = 1.0
        
        # New variables for non-blocking calibration
        self.calibration_step = 0
        self.calibration_samples = []
        self.calibration_data = []
        self.calibration_points_list = [
            (0.5, 0.5, "CENTER"),
            (0.2, 0.2, "TOP-LEFT"),
            (0.8, 0.2, "TOP-RIGHT"),
            (0.2, 0.8, "BOTTOM-LEFT"),
            (0.8, 0.8, "BOTTOM-RIGHT")
        ]
        
        # Display settings
        self.show_pointer = True
        self.show_trail = True
        self.pointer_size = 20
        
        # Scroll tracking
        self.scroll_offset_y = 0
        
        self.setup_ui()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Control Panel
        control_frame = tk.Frame(self.root, bg="#2c3e50", height=60)
        control_frame.pack(side=tk.TOP, fill=tk.X)
        control_frame.pack_propagate(False)
        
        # Buttons
        btn_style = {"bg": "#3498db", "fg": "white", "font": ("Arial", 10, "bold"),
                     "padx": 15, "pady": 8, "relief": tk.FLAT}
        
        tk.Button(control_frame, text="📄 Load PDF", command=self.load_pdf,
                  **btn_style).pack(side=tk.LEFT, padx=5, pady=10)
        
        tk.Button(control_frame, text="👁 Start Tracking", command=self.start_tracking,
                  **btn_style).pack(side=tk.LEFT, padx=5, pady=10)
        
        tk.Button(control_frame, text="⏸ Stop Tracking", command=self.stop_tracking,
                  **btn_style).pack(side=tk.LEFT, padx=5, pady=10)
        
        tk.Button(control_frame, text="🎯 Calibrate", command=self.calibrate,
                  **btn_style).pack(side=tk.LEFT, padx=5, pady=10)
        
        tk.Button(control_frame, text="🔥 Heatmap", command=self.show_heatmap,
                  **btn_style).pack(side=tk.LEFT, padx=5, pady=10)
        
        tk.Button(control_frame, text="💾 Export", command=self.export_data,
                  **btn_style).pack(side=tk.LEFT, padx=5, pady=10)
        
        # Toggle pointer button
        self.pointer_btn = tk.Button(control_frame, text="👆 Pointer: ON", 
                                     command=self.toggle_pointer,
                                     bg="#27ae60", fg="white", font=("Arial", 10, "bold"),
                                     padx=15, pady=8, relief=tk.FLAT)
        self.pointer_btn.pack(side=tk.LEFT, padx=5, pady=10)
        
        # Status label
        self.status_label = tk.Label(control_frame, text="Ready - Load a PDF to begin",
                                     bg="#2c3e50", fg="white", font=("Arial", 10))
        self.status_label.pack(side=tk.RIGHT, padx=20)
        
        # Main content area
        content_frame = tk.Frame(self.root)
        content_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Left side - PDF viewer
        pdf_frame = tk.Frame(content_frame, bg="#ecf0f1")
        pdf_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        tk.Label(pdf_frame, text="PDF Document - Your Gaze Pointer", 
                font=("Arial", 12, "bold"), bg="#ecf0f1").pack(pady=5)
        
        # Canvas for PDF with scrollbar
        canvas_frame = tk.Frame(pdf_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.pdf_canvas = tk.Canvas(canvas_frame, bg="white", highlightthickness=1,
                                    highlightbackground="#bdc3c7")
        scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.on_scrollbar)
        self.pdf_canvas.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.pdf_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Bind scroll events
        self.pdf_canvas.bind("<Configure>", self.on_canvas_configure)
        self.pdf_canvas.bind("<MouseWheel>", self.on_mousewheel)  # Windows/Mac
        self.pdf_canvas.bind("<Button-4>", self.on_mousewheel)    # Linux scroll up
        self.pdf_canvas.bind("<Button-5>", self.on_mousewheel)    # Linux scroll down
        
        # Bind configure to redraw PDF on resize
        self.pdf_canvas.bind("<Configure>", self.on_pdf_resize, add="+")
        
        # Page navigation
        nav_frame = tk.Frame(pdf_frame, bg="#ecf0f1")
        nav_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        
        tk.Button(nav_frame, text="◀ Previous", command=self.previous_page,
                 bg="#95a5a6", fg="white").pack(side=tk.LEFT, padx=5)
        
        self.page_label = tk.Label(nav_frame, text="Page: 0 / 0", font=("Arial", 10))
        self.page_label.pack(side=tk.LEFT, padx=10)
        
        tk.Button(nav_frame, text="Next ▶", command=self.next_page,
                 bg="#95a5a6", fg="white").pack(side=tk.LEFT, padx=5)
        
        # Right side - Panel
        right_frame = tk.Frame(content_frame, bg="#ecf0f1", width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)
        right_frame.pack_propagate(False)
        
        tk.Label(right_frame, text="Gaze Information", font=("Arial", 12, "bold"),
                bg="#ecf0f1").pack(pady=5)
        
        # --- REMOVED Statistics Panel ---
        
        # --- MODIFIED Hovered Text Box ---
        # This now expands to fill the space
        hover_frame = tk.LabelFrame(right_frame, text="Selected Text (from gaze)",
                                    font=("Arial", 10, "bold"), bg="#ecf0f1")
        hover_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.hover_text = tk.Text(hover_frame, bg="white",
                                  font=("Arial", 10), wrap=tk.WORD, fg="black",
                                  relief=tk.SUNKEN, borderwidth=1)
        self.hover_text.pack(padx=5, pady=5, fill=tk.BOTH, expand=True)
        # --- END OF MODIFICATION ---

        # Pointer settings
        settings_frame = tk.LabelFrame(right_frame, text="Pointer Settings",
                                      font=("Arial", 10, "bold"), bg="#ecf0f1")
        settings_frame.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(settings_frame, text="Pointer Size:", bg="#ecf0f1").pack(pady=2)
        self.size_scale = tk.Scale(settings_frame, from_=10, to=50, orient=tk.HORIZONTAL,
                                   command=self.update_pointer_size, bg="#ecf0f1")
        self.size_scale.set(20)
        self.size_scale.pack(fill=tk.X, padx=10, pady=2)
        
        self.trail_var = tk.BooleanVar(value=True)
        tk.Checkbutton(settings_frame, text="Show Trail Effect", variable=self.trail_var,
                      bg="#ecf0f1", command=self.toggle_trail).pack(pady=5)
        
    def on_scrollbar(self, *args):
        self.pdf_canvas.yview(*args)
        self.update_scroll_offset()
        
    def on_mousewheel(self, event):
        if event.widget == self.pdf_canvas or self.pdf_canvas.winfo_containing(event.x_root, event.y_root) == self.pdf_canvas:
            if event.num == 5 or event.delta < 0:  # Scroll down
                self.pdf_canvas.yview_scroll(1, "units")
            elif event.num == 4 or event.delta > 0:  # Scroll up
                self.pdf_canvas.yview_scroll(-1, "units")
            self.update_scroll_offset()
        return "break"
        
    def on_canvas_configure(self, event):
        self.update_scroll_offset()
        
    def on_pdf_resize(self, event):
        if self.pdf_document and self.pdf_image_width != event.width:
             self.display_pdf_page()
        
    def update_scroll_offset(self):
        scroll_region = self.pdf_canvas.cget("scrollregion").split()
        if scroll_region and len(scroll_region) == 4:
            total_height = float(scroll_region[3])
            if total_height > 0:
                yview = self.pdf_canvas.yview()
                self.scroll_offset_y = int(yview[0] * total_height)
            else:
                self.scroll_offset_y = 0
        else:
            self.scroll_offset_y = 0
    
    def load_pdf(self):
        filepath = filedialog.askopenfilename(
            title="Select PDF File",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
            
        try:
            self.pdf_document = fitz.open(filepath)
            self.total_pages = len(self.pdf_document)
            self.current_page = 0
            self.heatmap_data = []
            self.scroll_offset_y = 0
            
            self.display_pdf_page()
            self.status_label.config(text=f"Loaded: {filepath.split('/')[-1]}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load PDF: {str(e)}")
    
    def display_pdf_page(self):
        if not self.pdf_document:
            return
            
        page = self.pdf_document[self.current_page]
        
        # --- Use the variable from __init__ ---
        zoom = self.pdf_zoom
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        
        # --- Store original pixmap width before resizing ---
        pix_width = pix.width
        
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        canvas_width = self.pdf_canvas.winfo_width()
        if canvas_width <= 1:
            canvas_width = 800
            
        ratio = canvas_width / img.width
        
        # --- SAVE THE DISPLAY RATIO ---
        self.display_ratio = canvas_width / pix_width # Save the ratio
        
        new_height = int(img.height * ratio)
        img = img.resize((canvas_width, new_height), Image.Resampling.LANCZOS)
        
        self.pdf_image_width = canvas_width
        self.pdf_image_height = new_height
        self.pdf_image = ImageTk.PhotoImage(img)
        
        self.pdf_canvas.delete("all")
        self.pdf_canvas.create_image(0, 0, anchor=tk.NW, image=self.pdf_image)
        self.pdf_canvas.config(scrollregion=(0, 0, canvas_width, new_height))
        
        self.pdf_canvas.yview_moveto(0)
        self.update_scroll_offset()
        
        self.page_label.config(text=f"Page: {self.current_page + 1} / {self.total_pages}")
        
    def previous_page(self):
        if self.pdf_document and self.current_page > 0:
            self.current_page -= 1
            self.display_pdf_page()
            
    def next_page(self):
        if self.pdf_document and self.current_page < self.total_pages - 1:
            self.current_page += 1
            self.display_pdf_page()
    
    def start_tracking(self):
        if self.is_tracking:
            messagebox.showinfo("Info", "Tracking is already active")
            return
            
        if not self.pdf_document:
            messagebox.showwarning("Warning", "Please load a PDF first")
            return
        
        self.camera = cv2.VideoCapture(0)
        
        if not self.camera.isOpened():
            messagebox.showerror("Error", "Could not open webcam")
            return
        
        self.is_tracking = True
        self.status_label.config(text="👁 Tracking active - Calibrate for accuracy!")
        
        self.tracking_thread = threading.Thread(target=self.tracking_loop, daemon=True)
        self.tracking_thread.start()
        
        self.update_gaze_pointer()
        
    def stop_tracking(self):
        self.is_tracking = False
        
        if self.camera:
            self.camera.release()
            self.camera = None
            
        self.status_label.config(text="Tracking stopped")
        self.current_gaze_point = None
        self.pdf_canvas.delete("gaze_pointer")
        
    def tracking_loop(self):
        """Main tracking loop (runs in separate thread)"""
        while self.is_tracking and self.camera:
            ret, frame = self.camera.read()
            
            if not ret:
                continue
                
            # Get eye position (raw, uncalibrated 0-1)
            gaze_point = self.eye_tracker.get_eye_position(frame)
            
            if gaze_point:
                self.raw_gaze_point = gaze_point
                
                # Apply calibration
                centered_x = gaze_point[0] - self.gaze_center_x
                centered_y = gaze_point[1] - self.gaze_center_y
            
                # 2. Apply scale and add back the target center (0.5)
                adjusted_x = (centered_x * self.gaze_scale_x) + 0.5
                adjusted_y = (centered_y * self.gaze_scale_y) + 0.5
                
                # 3. Clamp to valid range
                adjusted_x = max(0, min(1, adjusted_x))
                adjusted_y = max(0, min(1, adjusted_y))
                
                # Add to smoothing buffer (UNCHANGED per request)
                self.gaze_smoothing_buffer.append((adjusted_x, adjusted_y))
                
                # Apply smoothing by averaging buffer
                if len(self.gaze_smoothing_buffer) > 0:
                    smoothed_x = np.mean([g[0] for g in self.gaze_smoothing_buffer])
                    smoothed_y = np.mean([g[1] for g in self.gaze_smoothing_buffer])
                else:
                    smoothed_x = adjusted_x
                    smoothed_y = adjusted_y
                
                # Store gaze data (use smoothed values)
                self.gaze_history.append((smoothed_x, smoothed_y, time.time()))
                
                # Map to PDF coordinates
                visible_height = self.pdf_canvas.winfo_height()
                pdf_x = int(smoothed_x * self.pdf_image_width)
                pdf_y = int(smoothed_y * visible_height) + self.scroll_offset_y
                
                self.current_gaze_point = (pdf_x, pdf_y)
                self.gaze_trail.append((pdf_x, pdf_y))
                
                # Store absolute position for heatmap
                self.heatmap_data.append((pdf_x, pdf_y, self.current_page))
                
                # --- NEW DWELL DETECTION LOGIC ---
                if self.current_gaze_point:
                    if self.last_dwell_position is None:
                        # Start tracking a new potential dwell
                        self.last_dwell_position = self.current_gaze_point
                        self.dwell_start_time = time.time()
                    else:
                        # Calculate distance from last dwell start position
                        dist_x = self.current_gaze_point[0] - self.last_dwell_position[0]
                        dist_y = self.current_gaze_point[1] - self.last_dwell_position[1]
                        distance = (dist_x**2 + dist_y**2)**0.5
                        
                        if distance < self.dwell_threshold_distance:
                            # Gaze is still inside the dwell radius
                            if (time.time() - self.dwell_start_time) > self.dwell_threshold_time:
                                # DWELL DETECTED!
                                # Schedule the text extraction on the main thread
                                self.root.after(0, self.handle_dwell_detection, self.current_gaze_point)
                                
                                # Reset dwell to prevent rapid re-triggering
                                self.last_dwell_position = None
                                self.dwell_start_time = None
                        else:
                            # Gaze moved out of radius, reset
                            self.last_dwell_position = self.current_gaze_point
                            self.dwell_start_time = time.time()
                # --- END OF DWELL DETECTION LOGIC ---

            else:
                self.raw_gaze_point = None
                self.current_gaze_point = None
                
                # --- ADDED: No gaze, reset dwell ---
                self.last_dwell_position = None
                self.dwell_start_time = None
                
            time.sleep(0.01) # Sleep for 10ms (100 FPS cap)
    
    def update_gaze_pointer(self):
        """Update gaze pointer on PDF"""
        if not self.is_tracking:
            return
        
        # Delete old pointer and trail
        self.pdf_canvas.delete("gaze_pointer")
        
        # Get visible area boundaries in absolute coordinates
        visible_top = self.scroll_offset_y
        visible_bottom = visible_top + self.pdf_canvas.winfo_height()
        
        # Draw trail
        if self.show_trail and len(self.gaze_trail) > 1:
            trail_points = list(self.gaze_trail)
            for i in range(len(trail_points) - 1):
                x1, y1 = trail_points[i]
                x2, y2 = trail_points[i + 1]
                
                opacity = int(255 * (i + 1) / len(trail_points))
                color = f'#{opacity:02x}{opacity:02x}ff'
                
                # Use absolute coordinates (x, y)
                self.pdf_canvas.create_line(x1, y1, x2, y2, 
                                           fill=color, width=2, smooth=True, 
                                           tags="gaze_pointer")
        
        # Draw pointer
        if self.show_pointer and self.current_gaze_point:
            x, y = self.current_gaze_point
            
            # Only draw if currently in the visible vertical area
            if visible_top <= y <= visible_bottom:
                r = self.pointer_size
                
                # Use absolute coordinates (x, y)
                self.pdf_canvas.create_oval(x-r-5, y-r-5, x+r+5, y+r+5,
                                           outline="#00ff00", width=2, dash=(4, 4), 
                                           tags="gaze_pointer")
                
                self.pdf_canvas.create_oval(x-r, y-r, x+r, y+r,
                                           fill="#00ff00", outline="#00aa00", width=3, 
                                           tags="gaze_pointer")
                
                self.pdf_canvas.create_oval(x-5, y-5, x+5, y+5,
                                           fill="red", outline="", 
                                           tags="gaze_pointer")
                
                self.pdf_canvas.create_line(x-r-10, y, x-r, y, fill="red", width=2, 
                                           tags="gaze_pointer")
                self.pdf_canvas.create_line(x+r, y, x+r+10, y, fill="red", width=2, 
                                           tags="gaze_pointer")
                self.pdf_canvas.create_line(x, y-r-10, x, y-r, fill="red", width=2, 
                                           tags="gaze_pointer")
                self.pdf_canvas.create_line(x, y+r, x, y+r+10, fill="red", width=2, 
                                           tags="gaze_pointer")

        # Ensure pointer is always on top of the PDF image
        self.pdf_canvas.tag_raise("gaze_pointer")
        
        # --- REMOVED call to self.update_stats() ---
        
        # Schedule next update
        if self.is_tracking:
            self.root.after(33, self.update_gaze_pointer) # ~30 FPS UI refresh
    
    # --- ENTIRE update_stats FUNCTION REMOVED ---
    
    def toggle_pointer(self):
        self.show_pointer = not self.show_pointer
        status = "ON" if self.show_pointer else "OFF"
        color = "#27ae60" if self.show_pointer else "#e74c3c"
        self.pointer_btn.config(text=f"👆 Pointer: {status}", bg=color)
    
    def toggle_trail(self):
        self.show_trail = self.trail_var.get()
        if not self.show_trail:
            self.gaze_trail.clear()
    
    def update_pointer_size(self, value):
        self.pointer_size = int(value)
    
    # --- NEW Dwell Detection Handler Function ---
    
    def handle_dwell_detection(self, gaze_point):
        """Finds, summarizes, and displays text at the gaze point after a dwell."""
        
        # Don't do anything if we don't have a valid ratio or doc
        if not self.pdf_document or self.display_ratio == 0:
            return
            
        pdf_x, pdf_y = gaze_point
        
        try:
            # 1. Convert from scaled image coordinates to pixmap coordinates
            pix_x = pdf_x / self.display_ratio
            pix_y = pdf_y / self.display_ratio
            
            # 2. Convert from pixmap coordinates to original PDF page coordinates
            page_x = pix_x / self.pdf_zoom
            page_y = pix_y / self.pdf_zoom
            
            point = fitz.Point(page_x, page_y)
            
            # 3. Get the current page and find the text
            page = self.pdf_document[self.current_page]
            blocks = page.get_text("blocks") # Get text blocks
            
            found_text = "No text found at this position."
            for (x0, y0, x1, y1, text, _, _) in blocks:
                r = fitz.Rect(x0, y0, x1, y1)
                if point in r: # Check if the gaze point is inside this block's box
                    found_text = text
                    break # Found the first matching block
                    
            # --- START OF MODIFICATION ---
            
            # 4. Summarize the found text
            # We run this in a thread so it doesn't freeze the app
            if self.can_summarize:
                threading.Thread(target=self.summarize_and_display, 
                                 args=(found_text,), 
                                 daemon=True).start()
            else:
                # If summarizer failed, just show the raw text
                self.hover_text.delete(1.0, tk.END)
                self.hover_text.insert(1.0, found_text.strip())
                
                # Start the 15-second clear timer
                if self.clear_text_timer:
                    self.root.after_cancel(self.clear_text_timer)
                self.clear_text_timer = self.root.after(15000, self.clear_selected_text)

            
            # --- END OF MODIFICATION ---
            
        except Exception as e:
            print(f"Error during dwell detection: {e}")

    # --- ADD THIS NEW HELPER FUNCTION ---
    # We need this so the API call doesn't freeze your UI
    
    def summarize_and_display(self, text):
        """Helper to run summarizer in a thread and post result to UI."""
        
        # This part (API call) can be slow, so it runs in a thread
        summary = self.summarize_text(text.strip())
        
        # This part (updating the UI) MUST run in the main thread
        def update_ui():
            self.hover_text.delete(1.0, tk.END)
            self.hover_text.insert(1.0, summary)
            
            if self.clear_text_timer:
                self.root.after_cancel(self.clear_text_timer)
            self.clear_text_timer = self.root.after(15000, self.clear_selected_text)
        
        # Schedule the UI update
        self.root.after(0, update_ui)

    def clear_selected_text(self):
        """Clears the selected text box."""
        self.hover_text.delete(1.0, tk.END)
        self.clear_text_timer = None

    # --- NEW Function to Summarize Text (using requests) ---
    
    def summarize_text(self, text_to_summarize):
        """Summarizes the given text using the Gemini API via requests."""
        if not self.can_summarize:
            return "Error: Summarizer not initialized."
            
        if len(text_to_summarize) < 50: # Don't summarize very short text
            return text_to_summarize # Just return the original
            
        # Use a modern model name
        url = f"https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key={self.API_KEY}"        
        headers = {
            "Content-Type": "application/json"
        }
        
        data = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": f"Summarize the following text in one or two concise sentences:\n\n---\n{text_to_summarize}\n---"
                        }
                    ]
                }
            ]
        }
        
        try:
            # Make the API call
            response = requests.post(url, headers=headers, data=json.dumps(data), timeout=10)
            
            # Check for a successful response
            response.raise_for_status() 
            
            # Parse the JSON response
            result = response.json()
            summary = result['candidates'][0]['content']['parts'][0]['text']
            return summary.strip()
            
        except requests.exceptions.HTTPError as http_err:
            print(f"HTTP error occurred: {http_err}")
            print(f"Response content: {response.text}")
            return f"Error: API request failed ({response.status_code}). Check your API key or model name."
        except Exception as e:
            print(f"Error during summarization: {e}")
            return "Error generating summary."
            
    # --- END OF NEW FUNCTIONS ---

    
    # --- CALIBRATION LOGIC ---
    
    def calibrate(self):
        """Starts the non-blocking calibration process."""
        if not self.is_tracking:
            messagebox.showwarning("Warning", "Please start tracking first")
            return
            
        msg = """Multi-Point Calibration:

You'll look at 5 points on the screen:
1. CENTER
2. TOP-LEFT
3. TOP-RIGHT
4. BOTTOM-LEFT
5. BOTTOM-RIGHT

Look at each point for 2 seconds.
Move only your EYES, keep head still!

Click OK to start."""
        
        result = messagebox.askokcancel("Calibration", msg)
        if not result:
            return
        
        # Reset calibration data
        self.calibration_step = 0
        self.calibration_data = []
        self.gaze_smoothing_buffer.clear() # Clear smoothing
        self.pdf_canvas.delete("gaze_pointer") # Hide pointer
        
        # Start the first step
        self.run_calibration_step()

    def run_calibration_step(self):
        """Shows one calibration point and schedules data collection."""
        if self.calibration_step >= len(self.calibration_points_list):
            # We are done!
            self.finish_calibration()
            return

        target_x, target_y, name = self.calibration_points_list[self.calibration_step]
        
        # Show calibration point
        self.pdf_canvas.delete("calibration_target")
        canvas_width = self.pdf_canvas.winfo_width()
        canvas_height = self.pdf_canvas.winfo_height()
        
        x = int(target_x * canvas_width)
        y = int(target_y * canvas_height)
        
        # Draw target (using canvas coordinates, not absolute)
        self.pdf_canvas.create_oval(x-30, y-30, x+30, y+30, 
                                    fill="red", outline="white", width=3, 
                                    tags="calibration_target")
        self.pdf_canvas.create_text(x, y-50, text=f"Look at {name}", 
                                   font=("Arial", 14, "bold"), fill="red",
                                   tags="calibration_target")
        
        # Reset sample list for this new point
        self.calibration_samples = []
        
        # Schedule the data collection to start after 250ms (to give user time to look)
        self.root.after(250, self.collect_calibration_data, time.time())

    def collect_calibration_data(self, start_time):
        """Collects data for 2 seconds without blocking the UI."""
        
        # Collect data for 2 seconds
        if time.time() - start_time < 2.0:
            if self.raw_gaze_point:
                self.calibration_samples.append(self.raw_gaze_point)
            
            # Schedule next collection
            self.root.after(33, self.collect_calibration_data, start_time)
        else:
            # 2 seconds are over, process the data for this point
            if len(self.calibration_samples) > 10:
                avg_gaze_x = np.mean([s[0] for s in self.calibration_samples])
                avg_gaze_y = np.mean([s[1] for s in self.calibration_samples])
                
                # Get the target data
                target_x, target_y, _ = self.calibration_points_list[self.calibration_step]
                self.calibration_data.append((target_x, target_y, avg_gaze_x, avg_gaze_y))
            else:
                print(f"Warning: Not enough samples for point {self.calibration_step}")

            # Move to the next step
            self.calibration_step += 1
            self.run_calibration_step()

    def finish_calibration(self):
        """Called after all points are done. Calculates parameters."""
        
        self.pdf_canvas.delete("calibration_target")
        self.gaze_smoothing_buffer.clear()
        
        if len(self.calibration_data) < 3:
            messagebox.showerror("Error", "Calibration failed. Not enough data collected. Please ensure webcam is clear and face is well-lit.")
            return

        # Calculate calibration parameters
        target_x_list = [d[0] for d in self.calibration_data]
        target_y_list = [d[1] for d in self.calibration_data]
        gaze_x_list = [d[2] for d in self.calibration_data]
        gaze_y_list = [d[3] for d in self.calibration_data]
        
        # Calculate center offset
        center_data = self.calibration_data[0] # First point is center
        self.gaze_center_x = center_data[2]
        self.gaze_center_y = center_data[3]
        
        # Calculate scale
        gaze_x_range = max(gaze_x_list) - min(gaze_x_list)
        gaze_y_range = max(gaze_y_list) - min(gaze_y_list)
        target_x_range = max(target_x_list) - min(target_x_list)
        target_y_range = max(target_y_list) - min(target_y_list)
        
        if gaze_x_range > 0.01:
            self.gaze_scale_x = target_x_range / gaze_x_range
        else:
            self.gaze_scale_x = 1.0 # Avoid division by zero
            
        if gaze_y_range > 0.01:
            self.gaze_scale_y = target_y_range / gaze_y_range
        else:
            self.gaze_scale_y = 1.0 # Avoid division by zero
                
        self.is_calibrated = True
        
        messagebox.showinfo("Success", 
            f"Calibration complete!\n\n"
            f"Center X: {self.gaze_center_x:.3f}\n"  # <-- STABILITY FIX
            f"Center Y: {self.gaze_center_y:.3f}\n"  # <-- STABILITY FIX
            f"Scale X: {self.gaze_scale_x:.3f}\n"
            f"Scale Y: {self.gaze_scale_y:.3f}\n\n"
            f"The gaze pointer should now track your pupils accurately!")
            
    #
    # *** END OF CALIBRATION REWRITE ***
    #

    def show_heatmap(self):
        if not self.heatmap_data:
            messagebox.showinfo("Info", "No gaze data collected yet.\n\nStart tracking first!")
            return
            
        page_data = [(x, y) for x, y, p in self.heatmap_data if p == self.current_page]
        
        if not page_data:
            messagebox.showinfo("Info", f"No gaze data for page {self.current_page + 1}.\n\nTry tracking while viewing this page.")
            return
        
        heatmap = np.zeros((self.pdf_image_height, self.pdf_image_width), dtype=np.float32)
        
        radius = self.pointer_size * 2
        
        for x, y in page_data:
            if 0 <= x < self.pdf_image_width and 0 <= y < self.pdf_image_height:
                cv2.circle(heatmap, (x, y), radius, 1, -1)
        
        blur_kernel_size = int(radius * 1.5)
        if blur_kernel_size % 2 == 0:
            blur_kernel_size += 1
            
        heatmap = cv2.GaussianBlur(heatmap, (blur_kernel_size, blur_kernel_size), 0)
        
        if heatmap.max() > 0:
            heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
            heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            
            heatmap_img = Image.fromarray(cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB))
            heatmap_img.putalpha(128)
            
            self.display_pdf_page()
            
            overlay_pil = Image.new('RGBA', (self.pdf_image_width, self.pdf_image_height), 
                                   (255, 255, 255, 0))
            overlay_pil.paste(heatmap_img, (0, 0), mask=heatmap_img)
            
            overlay_tk = ImageTk.PhotoImage(overlay_pil)
            
            self.pdf_canvas.create_image(0, 0, anchor=tk.NW, image=overlay_tk)
            self.pdf_canvas.image_overlay = overlay_tk 
            
            messagebox.showinfo("Heatmap", 
                f"Showing heatmap with {len(page_data)} gaze points.\n\n"
                f"Red = most attention\nBlue = less attention")
        else:
            messagebox.showinfo("Info", "Heatmap could not be generated.")
    
    def export_data(self):
        if not self.heatmap_data:
            messagebox.showinfo("Info", "No data to export")
            return
            
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
            
        try:
            with open(filepath, 'w') as f:
                f.write("x,y,page,timestamp\n")
                history_len = len(self.gaze_history)
                for i, (x, y, page) in enumerate(self.heatmap_data):
                    timestamp = self.gaze_history[min(i, history_len - 1)][2]
                    f.write(f"{x},{y},{page},{timestamp}\n")
                    
            messagebox.showinfo("Success", 
                f"Data exported to:\n{filepath}\n\n"
                f"Total points: {len(self.heatmap_data)}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Export failed: {str(e)}")
    
    def cleanup(self):
        self.stop_tracking()
        if self.pdf_document:
            self.pdf_document.close()


def main():
    root = tk.Tk()
    app = PDFEyeTrackingApp(root)
    
    root.protocol("WM_DELETE_WINDOW", lambda: (app.cleanup(), root.destroy()))
    
    root.mainloop()


if __name__ == "__main__":
    main()