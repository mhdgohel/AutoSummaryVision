# Resource Usage Report: PDF Eye Tracker

**Date:** 2025-12-14
**Application:** `pdf-eye-tracker.py`
**Test Duration:** 15 seconds

## Executive Summary
The application demonstrates efficient resource usage with moderate memory footprint and low average CPU consumption after initialization.

## Performance Metrics

| Metric | Average | Peak |
| :--- | :--- | :--- |
| **Memory (RAM)** | 166.0 MB | 245.9 MB |
| **CPU Usage** | 7.9% | 71.5% |

### Detailed Analysis
- **Memory:** The application uses approximately **166 MB** of RAM on average. Peak usage reached **246 MB**, likely during the loading of libraries (OpenCV, MediaPipe) and the GUI. This is well within acceptable limits for a modern desktop Python application.
- **CPU:** CPU usage averages around **8%**, which is quite efficient for an application processing video frames in real-time. The peak of **71.5%** occurs during startup and initialization of the MediaPipe models.

## Methodology
- **Tool:** `psutil` via custom monitoring script.
- **Process:** The application was launched, and its process ID was monitored for 15 seconds.
- **Sampling Interval:** 0.5 seconds for memory, 0.1 seconds for CPU.
