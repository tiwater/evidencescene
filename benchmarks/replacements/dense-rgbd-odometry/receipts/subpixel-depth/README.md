## Depth interpolation at subpixel correspondences

Frozen trial `aba21773bec5ea4055c713e6bec53c4c2ac0823e` uses bilinear inverse depth at subpixel optical-flow and descriptor matches. A plane induces affine inverse depth in normalized image coordinates. The trial uses the four neighboring depths only when all four pixels have valid foreground support and the depth range is within the existing 9 mm correspondence tolerance. Other matches retain their nearest-pixel depth. The same rule applies across all scenes and both SDK devices.

Evaluate all 28 previously inspected development conditions, including both mask modes and failed pose returns. Compare the complete paired matrix against the unchanged control before considering promotion. The official DexYCB s0 and reserved YCB-M outcomes remain unavailable for design.

The interpolation rule raised AUC on 22 of the 28 inspected conditions. Its largest gain was 0.00576 on the tomato recording with generated masks. On the moving-camera bowl it lowered AUC from 0.85064 to 0.69513. The equal-condition mean fell from 0.89874 to 0.89362. Both implementations returned 16,310 of 16,380 poses, with zero published rotation errors above 90 degrees. The production configuration retains nearest-pixel depth. [Full paired scores](summary.json) · [Bowl trajectory](bowl-poses.json.gz)
