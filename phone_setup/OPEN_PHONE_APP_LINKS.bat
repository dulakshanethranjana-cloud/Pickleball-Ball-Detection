@echo off
setlocal
rem Opens the official phone-app store pages and vendor PC-client pages in the
rem default browser. This script does NOT install anything silently: Android
rem and iOS require the user to install/approve the app from the official store.
rem Android APKs are not redistributed in this ZIP (third-party proprietary apps).
echo Opening official phone-camera app pages ...
echo.
echo   Android IP Webcam (recommended direct stream):
start "" "https://play.google.com/store/apps/details?id=com.pas.webcam"
echo   Android DroidCam:
start "" "https://play.google.com/store/apps/details?id=com.dev47apps.obsdroidcam"
echo   iPhone/iPad DroidCam:
start "" "https://apps.apple.com/us/app/droidcam-webcam-obs-camera/id1510258102"
echo   Android Iriun Webcam:
start "" "https://play.google.com/store/apps/details?id=com.jacksoftw.webcam"
echo   iPhone/iPad Iriun Webcam:
start "" "https://apps.apple.com/us/app/iriun-webcam-for-pc-and-mac/id1439303579"
echo   Windows DroidCam client (only for USB/virtual-webcam mode):
start "" "https://droidcam.app/windows/"
echo   Windows Iriun driver (only for USB/virtual-webcam mode):
start "" "https://iriun.com/"
echo.
echo QR codes: phone_setup\qr\  |  Full guide: phone_setup\PHONE_CAMERA_SETUP.md
pause
