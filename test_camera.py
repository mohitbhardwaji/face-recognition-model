#!/usr/bin/env python3
import cv2
import sys

def test_camera():
    print("Testing camera access...")
    
    # Try to open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Camera access denied or not available")
        print("\n🔧 Troubleshooting steps:")
        print("1. Grant camera permission in System Preferences > Security & Privacy > Camera")
        print("2. Close other apps that might be using the camera (Zoom, Teams, etc.)")
        print("3. Try running from a different terminal or IDE")
        return False
    
    print("✅ Camera access granted!")
    
    # Try to read a frame
    ret, frame = cap.read()
    if ret:
        print(f"✅ Camera working! Frame size: {frame.shape}")
        print("✅ Press any key in the camera window to close, or Ctrl+C here")
        
        # Show test window
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            cv2.putText(frame, "Camera Test - Press any key to exit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Camera Test', frame)
            
            if cv2.waitKey(1) != -1:  # Any key pressed
                break
    else:
        print("❌ Could not read from camera")
        
    cap.release()
    cv2.destroyAllWindows()
    return ret

if __name__ == "__main__":
    try:
        success = test_camera()
        if success:
            print("\n🎉 Camera test successful! You can now run the face recognition script.")
        else:
            print("\n❌ Camera test failed. Please check the troubleshooting steps above.")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n👋 Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during camera test: {e}")
        sys.exit(1)
