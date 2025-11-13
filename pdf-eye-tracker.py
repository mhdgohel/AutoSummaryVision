"""
PDF Eye Tracking Application
A complete application for tracking eye movements while reading PDF documents.

Requirements:
pip install opencv-python numpy PyMuPDF pillow tkinter mediapipe requests OneEuroFilter matplotlib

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
from OneEuroFilter import OneEuroFilter # <-- NEW AND CORRECT
import matplotlib.pyplot as plt # <-- NEW IMPORT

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
        
        # --- MODIFICATION: Using more precise pupil center landmarks ---
        # Eye landmark indices for MediaPipe Face Mesh
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        # Use the single, more accurate pupil center landmark
        self.LEFT_PUPIL = 473
        self.RIGHT_PUPIL = 468
        # --- END MODIFICATION ---
        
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
        
        # --- MODIFICATION: Get pupil center directly ---
        # Get LEFT eye data
        left_iris_x = face_landmarks.landmark[self.LEFT_PUPIL].x
        left_iris_y = face_landmarks.landmark[self.LEFT_PUPIL].y
        # --- END MODIFICATION ---
        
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
        
        # --- MODIFICATION: Get pupil center directly ---
        # Get RIGHT eye data
        right_iris_x = face_landmarks.landmark[self.RIGHT_PUPIL].x
        right_iris_y = face_landmarks.landmark[self.RIGHT_PUPIL].y
        # --- END MODIFICATION ---
        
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
        
        # Modern Dark Theme Colors
        self.colors = {
            'bg_primary': '#1a1d23',      # Main background
            'bg_secondary': '#23272e',    # Secondary background
            'bg_tertiary': '#2c313a',     # Tertiary background
            'accent_blue': '#3a86ff',     # Primary accent
            'accent_green': '#06d6a0',    # Success/active
            'accent_red': '#ef476f',      # Stop/warning
            'accent_purple': '#8338ec',   # Calibration
            'accent_orange': '#fb8500',   # Export/heatmap
            'text_primary': '#e8eaed',    # Primary text
            'text_secondary': '#9aa0a6',  # Secondary text
            'border': '#3c4047',          # Borders
            'hover': '#3a3f48'            # Hover state
        }
        
        # Configure root background
        self.root.configure(bg=self.colors['bg_primary'])
        
        # --- API Key for Summarization ---
        self.API_KEY = "AIzaSyBJDuvBfQ76ONnKC9bgENY_qLKg49YHqDs"  # <-- PASTE YOUR KEY HERE
        if self.API_KEY == "AIzaSyBJDuvBfQ76ONnKC9bgENY_qLKg49YHqDs": # Check if it's the default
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
        self.heatmap_data = [] # <-- This is still needed for the Export button
        self.current_gaze_point = None
        self.gaze_trail = deque(maxlen=20)
        self.graph_data = [] # <-- NEW: For storing graph data
        
        # --- MODIFICATION: Using the correct OneEuroFilter library ---
        
        # Set loop frequency (100 Hz, from 0.01s sleep in tracking_loop)
        self.loop_freq = 100
        
        # Filter config. You can tune these.
        # 'mincutoff': Decrease to make it smoother but laggier.
        # 'beta': Increase to reduce lag during fast moves.
        self.filter_config = {
            'mincutoff': 1.0, 
            'beta': 0.1,       # Reduced to increase smoothing
            'dcutoff': 1.0
        }
        
        # We need two separate filters, one for each axis
        # This is the CORRECT initialization, passing freq and config
        self.gaze_filter_x = OneEuroFilter(freq=self.loop_freq, **self.filter_config)
        self.gaze_filter_y = OneEuroFilter(freq=self.loop_freq, **self.filter_config)
        # --- END MODIFICATION ---
        
        # Threading
        self.tracking_thread = None
        self.raw_gaze_point = None
        
        # --- NEW VARIABLES for Dwell Detection ---
        self.dwell_start_time = None
        self.last_dwell_position = None
        self.dwell_threshold_distance = 150  # Max pixels gaze can move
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
        self.show_trail = False
        self.pointer_size = 20
        
        # Scroll tracking
        self.scroll_offset_y = 0
        self.is_calibrating = False
        self.is_summary_active = False
        # --- Heatmap variables removed ---
        self.setup_ui()
        
    def create_rounded_button(self, parent, text, command, bg_color):
        """Create a button with rounded appearance using a frame and label"""
        # Create a frame with padding to simulate rounded corners
        btn_frame = tk.Frame(parent, bg=self.colors['bg_secondary'])
        btn_frame.pack(side=tk.LEFT, padx=5, pady=15)
        
        # Inner frame for the button
        inner_frame = tk.Frame(btn_frame, bg=bg_color, highlightthickness=2, 
                              highlightbackground=bg_color, highlightcolor=bg_color)
        inner_frame.pack(padx=2, pady=2)
        
        # Button label
        btn = tk.Label(
            inner_frame,
            text=text,
            bg=bg_color,
            fg=self.colors['text_primary'],
            font=("Segoe UI", 10, "bold"),
            padx=20,
            pady=10,
            cursor="hand2"
        )
        btn.pack()
        
        # Bind click event
        btn.bind("<Button-1>", lambda e: command())
        inner_frame.bind("<Button-1>", lambda e: command())
        
        # Hover effects
        def on_enter(e):
            btn.config(bg=self.lighten_color(bg_color))
            inner_frame.config(bg=self.lighten_color(bg_color))
        
        def on_leave(e):
            btn.config(bg=bg_color)
            inner_frame.config(bg=bg_color)
        
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        inner_frame.bind("<Enter>", on_enter)
        inner_frame.bind("<Leave>", on_leave)
        
        return btn
    
    def lighten_color(self, hex_color):
        """Lighten a hex color by 20%"""
        hex_color = hex_color.lstrip('#')
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        r = min(255, int(r * 1.2))
        g = min(255, int(g * 1.2))
        b = min(255, int(b * 1.2))
        return f'#{r:02x}{g:02x}{b:02x}'
    
    def setup_ui(self):
        """Setup the user interface"""
        # Control Panel
        control_frame = tk.Frame(self.root, bg=self.colors['bg_secondary'], height=70)
        control_frame.pack(side=tk.TOP, fill=tk.X)
        control_frame.pack_propagate(False)
        
        # Create rounded buttons
        self.btn_load = self.create_rounded_button(
            control_frame, "📄 Load PDF", self.load_pdf, self.colors['accent_blue']
        )
        
        self.btn_start = self.create_rounded_button(
            control_frame, "👁 Start Tracking", self.start_tracking, self.colors['accent_green']
        )
        
        self.btn_stop = self.create_rounded_button(
            control_frame, "⏸ Stop Tracking", self.stop_tracking, self.colors['accent_red']
        )
        
        self.btn_calibrate = self.create_rounded_button(
            control_frame, "🎯 Calibrate", self.calibrate, self.colors['accent_purple']
        )
        
        # --- Heatmap button removed ---
        
        self.btn_export = self.create_rounded_button(
            control_frame, "💾 Export", self.export_data, self.colors['accent_orange']
        )
        
        self.btn_graph = self.create_rounded_button(
            control_frame, "📈 Show Filter Graph", self.generate_filter_graph, self.colors['accent_blue']
        )
        
        # Pointer toggle button (special handling for text updates)
        pointer_frame = tk.Frame(control_frame, bg=self.colors['bg_secondary'])
        pointer_frame.pack(side=tk.LEFT, padx=5, pady=15)
        
        pointer_inner = tk.Frame(pointer_frame, bg=self.colors['accent_green'], 
                                highlightthickness=2, highlightbackground=self.colors['accent_green'])
        pointer_inner.pack(padx=2, pady=2)
        
        self.pointer_btn = tk.Label(
            pointer_inner,
            text="👆 Pointer: ON",
            bg=self.colors['accent_green'],
            fg=self.colors['text_primary'],
            font=("Segoe UI", 10, "bold"),
            padx=20,
            pady=10,
            cursor="hand2"
        )
        self.pointer_btn.pack()
        self.pointer_btn_frame = pointer_inner  # Store reference to inner frame
        
        self.pointer_btn.bind("<Button-1>", lambda e: self.toggle_pointer())
        pointer_inner.bind("<Button-1>", lambda e: self.toggle_pointer())
        
        # Status label
        self.status_label = tk.Label(
            control_frame,
            text="Ready - Load a PDF to begin",
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_secondary'],
            font=("Segoe UI", 10)
        )
        self.status_label.pack(side=tk.RIGHT, padx=20)
        
        # Main content area
        content_frame = tk.Frame(self.root, bg=self.colors['bg_primary'])
        content_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Left side - PDF viewer
        pdf_frame = tk.Frame(content_frame, bg=self.colors['bg_secondary'])
        pdf_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        tk.Label(
            pdf_frame,
            text="📖 PDF Document Viewer",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_primary']
        ).pack(pady=10)
        
        # Canvas for PDF with scrollbar
        canvas_frame = tk.Frame(pdf_frame, bg=self.colors['bg_secondary'])
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5)
        
        self.pdf_canvas = tk.Canvas(
            canvas_frame,
            bg=self.colors['bg_tertiary'],
            highlightthickness=1,
            highlightbackground=self.colors['border']
        )
        scrollbar = tk.Scrollbar(
            canvas_frame,
            orient=tk.VERTICAL,
            command=self.on_scrollbar,
            bg=self.colors['bg_secondary'],
            troughcolor=self.colors['bg_tertiary'],
            activebackground=self.colors['accent_blue']
        )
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
        
        # Page navigation with rounded buttons
        nav_frame = tk.Frame(pdf_frame, bg=self.colors['bg_secondary'])
        nav_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=10)
        
        # Previous button
        prev_frame = tk.Frame(nav_frame, bg=self.colors['bg_secondary'])
        prev_frame.pack(side=tk.LEFT, padx=5)
        
        prev_inner = tk.Frame(prev_frame, bg=self.colors['bg_tertiary'], 
                             highlightthickness=2, highlightbackground=self.colors['bg_tertiary'])
        prev_inner.pack(padx=2, pady=2)
        
        prev_btn = tk.Label(
            prev_inner,
            text="◀ Previous",
            bg=self.colors['bg_tertiary'],
            fg=self.colors['text_primary'],
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=8,
            cursor="hand2"
        )
        prev_btn.pack()
        prev_btn.bind("<Button-1>", lambda e: self.previous_page())
        prev_inner.bind("<Button-1>", lambda e: self.previous_page())
        
        def prev_enter(e):
            prev_btn.config(bg=self.colors['hover'])
            prev_inner.config(bg=self.colors['hover'])
        def prev_leave(e):
            prev_btn.config(bg=self.colors['bg_tertiary'])
            prev_inner.config(bg=self.colors['bg_tertiary'])
        
        prev_btn.bind("<Enter>", prev_enter)
        prev_btn.bind("<Leave>", prev_leave)
        prev_inner.bind("<Enter>", prev_enter)
        prev_inner.bind("<Leave>", prev_leave)
        
        self.page_label = tk.Label(
            nav_frame,
            text="Page: 0 / 0",
            font=("Segoe UI", 11, "bold"),
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_primary']
        )
        self.page_label.pack(side=tk.LEFT, padx=15)
        
        # Next button
        next_frame = tk.Frame(nav_frame, bg=self.colors['bg_secondary'])
        next_frame.pack(side=tk.LEFT, padx=5)
        
        next_inner = tk.Frame(next_frame, bg=self.colors['bg_tertiary'], 
                             highlightthickness=2, highlightbackground=self.colors['bg_tertiary'])
        next_inner.pack(padx=2, pady=2)
        
        next_btn = tk.Label(
            next_inner,
            text="Next ▶",
            bg=self.colors['bg_tertiary'],
            fg=self.colors['text_primary'],
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=8,
            cursor="hand2"
        )
        next_btn.pack()
        next_btn.bind("<Button-1>", lambda e: self.next_page())
        next_inner.bind("<Button-1>", lambda e: self.next_page())
        
        def next_enter(e):
            next_btn.config(bg=self.colors['hover'])
            next_inner.config(bg=self.colors['hover'])
        def next_leave(e):
            next_btn.config(bg=self.colors['bg_tertiary'])
            next_inner.config(bg=self.colors['bg_tertiary'])
        
        next_btn.bind("<Enter>", next_enter)
        next_btn.bind("<Leave>", next_leave)
        next_inner.bind("<Enter>", next_enter)
        next_inner.bind("<Leave>", next_leave)
        
        # Right side - Panel
        right_frame = tk.Frame(content_frame, bg=self.colors['bg_secondary'], width=320)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)
        right_frame.pack_propagate(False)
        
        tk.Label(
            right_frame,
            text="👁 Gaze Information",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_primary']
        ).pack(pady=10)
        
        # Hovered Text Box
        hover_frame = tk.LabelFrame(
            right_frame,
            text="Selected Text (from gaze)",
            font=("Segoe UI", 11, "bold"),
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_primary'],
            borderwidth=1,
            relief=tk.FLAT
        )
        hover_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.hover_text = tk.Text(
            hover_frame,
            bg=self.colors['bg_tertiary'],
            font=("Segoe UI", 10),
            wrap=tk.WORD,
            fg=self.colors['text_primary'],
            relief=tk.FLAT,
            borderwidth=0,
            insertbackground=self.colors['accent_blue'],
            selectbackground=self.colors['accent_blue'],
            selectforeground=self.colors['text_primary']
        )
        self.hover_text.pack(padx=8, pady=8, fill=tk.BOTH, expand=True)

        # Pointer settings
        settings_frame = tk.LabelFrame(
            right_frame,
            text="⚙ Pointer Settings",
            font=("Segoe UI", 11, "bold"),
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_primary'],
            borderwidth=1,
            relief=tk.FLAT
        )
        settings_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(
            settings_frame,
            text="Pointer Size:",
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_secondary'],
            font=("Segoe UI", 10)
        ).pack(pady=(8, 2))
        
        self.size_scale = tk.Scale(
            settings_frame,
            from_=10,
            to=50,
            orient=tk.HORIZONTAL,
            command=self.update_pointer_size,
            bg=self.colors['bg_tertiary'],
            fg=self.colors['text_primary'],
            troughcolor=self.colors['bg_primary'],
            activebackground=self.colors['accent_blue'],
            highlightthickness=0,
            borderwidth=0,
            font=("Segoe UI", 9)
        )
        self.size_scale.set(20)
        self.size_scale.pack(fill=tk.X, padx=10, pady=5)
        
        self.trail_var = tk.BooleanVar(value=True)
        trail_check = tk.Checkbutton(
            settings_frame,
            text="Show Trail Effect",
            variable=self.trail_var,
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_primary'],
            selectcolor=self.colors['bg_tertiary'],
            activebackground=self.colors['bg_secondary'],
            activeforeground=self.colors['text_primary'],
            font=("Segoe UI", 10),
            command=self.toggle_trail,
            cursor="hand2"
        )
        trail_check.pack(pady=(5, 10))
        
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
            self.graph_data = [] # <-- NEW: Clear graph data on load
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
        
        # --- Heatmap state resets removed ---
        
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
        
        # --- THIS IS THE FIX ---
        # 0 is the default (now your iPhone)
        # 1 is usually the built-in MacBook camera
        self.camera = cv2.VideoCapture(1)
        # --- END FIX ---
        
        if not self.camera.isOpened():
            # Fallback in case '1' fails, try '0'
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                messagebox.showerror("Error", "Could not open webcam. Tried index 1 and 0.")
                return
            
        self.is_tracking = True
        self.status_label.config(text="👁 Tracking active - Calibrate for accuracy!")
        
        self.graph_data = [] # <-- NEW: Clear graph data on start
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
            t_start = time.time()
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
                
                # --- MODIFICATION: Apply One-Euro Filter Smoothing ---
                # This version of the filter does not need a timestamp
                smoothed_x = self.gaze_filter_x(adjusted_x)
                smoothed_y = self.gaze_filter_y(adjusted_y)
                # --- END MODIFICATION ---
                
                # --- NEW: Store data for graphing ---
                # We store the filter's INPUT (adjusted) vs its OUTPUT (smoothed)
                self.graph_data.append((
                    time.time(),       # Timestamp (index 0)
                    adjusted_x,        # Filter INPUT X (Calibrated) (index 1)
                    adjusted_y,        # Filter INPUT Y (Calibrated) (index 2)
                    smoothed_x,        # Filter OUTPUT X (Filtered & Calibrated) (index 3)
                    smoothed_y         # Filter OUTPUT Y (Filtered & Calibrated) (index 4)
                ))
                # --- END NEW ---
                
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
                # --- NEW DWELL DETECTION LOGIC ---
                if self.current_gaze_point:
                    if self.is_summary_active:
                        # If summary box is active, keep resetting the dwell timer
                        self.last_dwell_position = None
                        self.dwell_start_time = None
                    elif self.last_dwell_position is None:
                        # Summary is not active, start tracking a new potential dwell
                        self.last_dwell_position = self.current_gaze_point
                        self.dwell_start_time = time.time()
                    else:
                        # Summary is not active, check for a completed dwell
                        dist_x = self.current_gaze_point[0] - self.last_dwell_position[0]
                        dist_y = self.current_gaze_point[1] - self.last_dwell_position[1]
                        distance = (dist_x**2 + dist_y**2)**0.5
                        
                        if distance < self.dwell_threshold_distance:
                            # Gaze is still inside the dwell radius
                            if (time.time() - self.dwell_start_time) > self.dwell_threshold_time:
                                # DWELL DETECTED!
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
            
            # Maintain loop frequency
            elapsed = time.time() - t_start
            sleep_time = (1.0 / self.loop_freq) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            
    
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
        
        # --- MODIFIED: Draw pointer ---
        # Instead of a precise pointer, draw a large "area of precision" circle
        # centered on the average of the gaze trail.
        # The logic (dwell detection) still uses the precise self.current_gaze_point.
        if self.show_pointer and len(self.gaze_trail) > 0:
            
            # 1. Calculate the circle's center (a super-smoothed position)
            trail_points = list(self.gaze_trail)
            center_x = np.mean([p[0] for p in trail_points])
            center_y = np.mean([p[1] for p in trail_points])
            
            # 2. Get the radius from the slider and make it larger
            # You can change the '3' to make it bigger or smaller
            radius = self.pointer_size * 3  
            
            # 3. Check if the center is in the visible area
            if visible_top <= center_y <= visible_bottom:
                
                # Draw the large "Area of Precision" circle
                # A thick, dashed outline gives a nice "target" effect
                self.pdf_canvas.create_oval(
                    center_x - radius, center_y - radius,
                    center_x + radius, center_y + radius,
                    outline=self.colors['accent_green'], # Green to match old pointer
                    width=4,                             # Make it thick
                    dash=(5, 10),                        # Make it dashed
                    tags="gaze_pointer"
                )
                
                # Also draw a small dot at the center of the circle
                self.pdf_canvas.create_oval(
                    center_x - 3, center_y - 3,
                    center_x + 3, center_y + 3,
                    fill=self.colors['accent_green'],
                    outline="",
                    tags="gaze_pointer"
                )
        # --- END MODIFICATION ---

        # Ensure pointer is always on top of the PDF image
        self.pdf_canvas.tag_raise("gaze_pointer")
        
        # Schedule next update
        if self.is_tracking:
            self.root.after(33, self.update_gaze_pointer) # ~30 FPS UI refresh

    def toggle_pointer(self):
        self.show_pointer = not self.show_pointer
        status = "ON" if self.show_pointer else "OFF"
        color = self.colors['accent_green'] if self.show_pointer else self.colors['accent_red']
        self.pointer_btn.config(text=f"👆 Pointer: {status}", bg=color)
        self.pointer_btn_frame.config(bg=color, highlightbackground=color)
    
    def toggle_trail(self):
        self.show_trail = self.trail_var.get()
        if not self.show_trail:
            self.gaze_trail.clear()
    
    def update_pointer_size(self, value):
        self.pointer_size = int(value)
    
    def handle_dwell_detection(self, gaze_point):
        """Finds, summarizes, and displays text at the gaze point after a dwell."""
        
        # --- MODIFICATION 1: Only run if calibration is complete ---
        if not self.is_calibrated:
            return
        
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
            
            # --- MODIFICATION 2: Store default text and check against it ---
            default_text = "No text found at this position."
            found_text = default_text
            
            for (x0, y0, x1, y1, text, _, _) in blocks:
                r = fitz.Rect(x0, y0, x1, y1)
                if point in r: # Check if the gaze point is inside this block's box
                    found_text = text
                    break # Found the first matching block
            
            is_real_text = found_text != default_text
            self.is_summary_active = True
            
            # 4. Summarize or display the text
            if self.can_summarize and is_real_text:
                # Only summarize if it's enabled AND it's real text
                threading.Thread(target=self.summarize_and_display, 
                                 args=(found_text,), 
                                 daemon=True).start()
            else:
                # If summarizer is off OR it's not real text, just display the raw text
                self.hover_text.delete(1.0, tk.END)
                self.hover_text.insert(1.0, found_text.strip())
                
                # Start the 15-second clear timer
                if self.clear_text_timer:
                    self.root.after_cancel(self.clear_text_timer)
                self.clear_text_timer = self.root.after(20000, self.clear_selected_text)
            
        except Exception as e:
            print(f"Error during dwell detection: {e}")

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
            self.clear_text_timer = self.root.after(20000, self.clear_selected_text)
        
        # Schedule the UI update
        self.root.after(0, update_ui)

    def clear_selected_text(self):
        """Clears the selected text box."""
        self.hover_text.delete(1.0, tk.END)
        self.clear_text_timer = None
        self.is_summary_active = False

    def summarize_text(self, text_to_summarize):
        """Summarizes the given text using the Gemini API via requests."""
        if not self.can_summarize:
            return "Error: Summarizer not initialized."
            
        if len(text_to_summarize) < 20: # Don't summarize very short text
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
            
        self.is_calibrating = True
        
        # Reset calibration data
        self.calibration_step = 0
        self.calibration_data = []
        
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
                                    fill=self.colors['accent_red'], 
                                    outline=self.colors['text_primary'], 
                                    width=3, 
                                    tags="calibration_target")
        self.pdf_canvas.create_text(x, y-50, 
                                   text=f"Look at {name}", 
                                   font=("Segoe UI", 14, "bold"), 
                                   fill=self.colors['accent_red'],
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
        
        self.is_calibrating = False 
        
        self.pdf_canvas.delete("calibration_target")

        # --- MODIFICATION: Re-initialize the filter ---
        # This is the correct way to "reset" this filter,
        # preventing the post-calibration jump.
        self.gaze_filter_x = OneEuroFilter(freq=self.loop_freq, **self.filter_config)
        self.gaze_filter_y = OneEuroFilter(freq=self.loop_freq, **self.filter_config)
        # --- END MODIFICATION ---
        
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
            f"Center X: {self.gaze_center_x:.3f}\n"
            f"Center Y: {self.gaze_center_y:.3f}\n"
            f"Scale X: {self.gaze_scale_x:.3f}\n"
            f"Scale Y: {self.gaze_scale_y:.3f}\n\n"
            f"The gaze pointer should now track your pupils accurately!")

    # --- show_heatmap FUNCTION ENTIRELY REMOVED ---
    
    def generate_filter_graph(self):
        """Generates and displays a matplotlib graph of raw vs. filtered gaze data."""
        if not self.is_tracking:
            messagebox.showwarning("Warning", "Start tracking first to collect data.")
            return

        if len(self.graph_data) < 100: # Need at least a few seconds of data
            messagebox.showinfo("Info", "Collecting more data... Please wait a few seconds and try again.")
            return

        try:
            # Get all data
            data = np.array(self.graph_data)
            
            # Get timestamps
            timestamps = data[:, 0]
            start_time = timestamps[0]
            relative_time = timestamps - start_time
            
            # Get last 30 seconds of data
            end_time_point = relative_time[-1]
            start_time_point = max(0, end_time_point - 30)
            
            # Filter data for the last 30 seconds
            mask = (relative_time >= start_time_point) & (relative_time <= end_time_point)
            
            plot_time = relative_time[mask]
            
            # Get the filter's INPUT data
            plot_input_x = data[mask, 1] 
            plot_input_y = data[mask, 2]
            
            # Get the filter's OUTPUT data
            plot_output_x = data[mask, 3]
            plot_output_y = data[mask, 4]

            if len(plot_time) == 0:
                messagebox.showinfo("Info", "No data in the time range.")
                return

            # Create the plot
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
            fig.suptitle("Raw vs. Filtered Gaze Data (Last 30 Seconds)", fontsize=16)

            # Plot X-axis data
            ax1.plot(plot_time, plot_input_x, 'r-', label='Input X (Calibrated, Jittery)', alpha=0.5)
            ax1.plot(plot_time, plot_output_x, 'b-', label='Output X (Filtered, Smooth)', linewidth=2)
            ax1.set_ylabel("Gaze X Position (Normalized)")
            ax1.legend()
            ax1.grid(True)

            # Plot Y-axis data
            ax2.plot(plot_time, plot_input_y, 'r-', label='Input Y (Calibrated, Jittery)', alpha=0.5)
            ax2.plot(plot_time, plot_output_y, 'b-', label='Output Y (Filtered, Smooth)', linewidth=2)
            ax2.set_xlabel(f"Time (seconds, from {start_time_point:.1f}s to {end_time_point:.1f}s)")
            ax2.set_ylabel("Gaze Y Position (Normalized)")
            ax2.legend()
            ax2.grid(True)

            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            # block=False prevents the main app from freezing
            plt.show(block=False) 
        except Exception as e:
            messagebox.showerror("Graph Error", f"Could not generate graph: {e}")
            
    def export_data(self):
        if not self.heatmap_data:
            messagebox.showinfo("Info", "No data to export")
            return
            
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files","*.*")]
        )
        
        if not filepath:
            return
            
        try:
            with open(filepath, 'w') as f:
                f.write("x,y,page,timestamp\n")
                history_len = len(self.gaze_history)
                for i, (x, y, page) in enumerate(self.heatmap_data):
                    # Gracefully handle if gaze_history is shorter
                    if i < history_len:
                        timestamp = self.gaze_history[i][2]
                    else:
                        timestamp = "N/A" # Or use the last known timestamp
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