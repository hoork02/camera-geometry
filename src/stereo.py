from geometry import dehomogenize, homogenize, draw_epipolar, visualize_pcd
import numpy as np
import cv2
import os


def find_fundamental_matrix(shape, pts1, pts2):
    """
    Computes Fundamental Matrix F that relates points in two images by the:

        [u' v' 1] F [u v 1]^T = 0
        or
        l = F [u v 1]^T  -- the epipolar line for point [u v] in image 2
        [u' v' 1] F = l'   -- the epipolar line for point [u' v'] in image 1

    Where (u,v) and (u',v') are the 2D image coordinates of the left and
    the right images respectively.

    Inputs:
    - shape: Tuple containing shape of img1
    - pts1: Numpy array of shape (N,2) giving image coordinates in img1
    - pts2: Numpy array of shape (N,2) giving image coordinates in img2

    Returns:
    - F: Numpy array of shape (3,3) giving the fundamental matrix F
    """
    # Normalize points: scale by image size and center at 0
    H, W = shape[0], shape[1]
    
    # Compute mean and scale for normalization
    mean1 = np.mean(pts1, axis=0)
    mean2 = np.mean(pts2, axis=0)
    
    # Scale by image size (use max dimension for isotropic scaling)
    scale1 = max(W, H)
    scale2 = max(W, H)
    
    # Normalization matrices
    T1 = np.array([[1/scale1, 0, -mean1[0]/scale1],
                   [0, 1/scale1, -mean1[1]/scale1],
                   [0, 0, 1]])
    T2 = np.array([[1/scale2, 0, -mean2[0]/scale2],
                   [0, 1/scale2, -mean2[1]/scale2],
                   [0, 0, 1]])
    
    # Normalize points
    pts1_hom = homogenize(pts1)  # (N, 3)
    pts2_hom = homogenize(pts2)  # (N, 3)
    
    pts1_norm = (T1 @ pts1_hom.T).T  # (N, 3)
    pts2_norm = (T2 @ pts2_hom.T).T  # (N, 3)
    
    # Build constraint matrix A for eight-point algorithm
    # For each correspondence: [u' v' 1] F [u v 1]^T = 0
    # This expands to: u'u*f11 + u'v*f12 + u'*f13 + v'u*f21 + v'v*f22 + v'*f23 + u*f31 + v*f32 + f33 = 0
    # Stacking F as [f11, f12, f13, f21, f22, f23, f31, f32, f33]
    N = pts1_norm.shape[0]
    A = np.zeros((N, 9))
    
    for i in range(N):
        u1, v1, w1 = pts1_norm[i]
        u2, v2, w2 = pts2_norm[i]
        
        # Epipolar constraint: [u2 v2 w2] F [u1 v1 w1]^T = 0
        # Expanded: u2*u1*f11 + u2*v1*f12 + u2*w1*f13 + v2*u1*f21 + v2*v1*f22 + v2*w1*f23 + w2*u1*f31 + w2*v1*f32 + w2*w1*f33 = 0
        A[i] = [u2*u1, u2*v1, u2*w1, v2*u1, v2*v1, v2*w1, w2*u1, w2*v1, w2*w1]
    
    # Solve for F using SVD: find the null space of A
    U, s, Vt = np.linalg.svd(A)
    F_vec = Vt[-1, :]  # Last row of V^T (corresponds to smallest singular value)
    F_norm = F_vec.reshape(3, 3)
    
    # Enforce rank 2 constraint: set smallest singular value to 0
    U_F, s_F, Vt_F = np.linalg.svd(F_norm)
    s_F[2] = 0  # Set smallest singular value to 0
    F_norm_rank2 = U_F @ np.diag(s_F) @ Vt_F
    
    # Denormalize: F = T2^T @ F_norm @ T1
    F = T2.T @ F_norm_rank2 @ T1
    
    return F


def compute_epipoles(F):
    """
    Given a Fundamental Matrix F, return the epipoles represented in
    homogeneous coordinates.

    Check: e2@F and F@e1 should be close to [0,0,0]

    Inputs:
    - F: the fundamental matrix

    Return:
    - e1: the epipole for image 1 in homogeneous coordinates
    - e2: the epipole for image 2 in homogeneous coordinates
    """
    # Epipole e1: right null space of F (F @ e1 = 0)
    # Epipole e2: left null space of F (F^T @ e2 = 0)
    
    # Find right null space of F
    U1, s1, Vt1 = np.linalg.svd(F)
    e1 = Vt1[-1, :]  # Last row of V^T (corresponds to smallest singular value)
    e1 = e1 / np.linalg.norm(e1)  # Normalize (optional, but good practice)
    
    # Find left null space of F (right null space of F^T)
    U2, s2, Vt2 = np.linalg.svd(F.T)
    e2 = Vt2[-1, :]  # Last row of V^T (corresponds to smallest singular value)
    e2 = e2 / np.linalg.norm(e2)  # Normalize (optional, but good practice)
    
    return e1, e2


def find_triangulation(K1, K2, F, pts1, pts2):
    """
    Extracts 3D points from 2D points and camera matrices. Let X be a
    point in 3D in homogeneous coordinates. For two cameras, we have

        p1 === M1 X
        p2 === M2 X

    Triangulation is to solve for X given p1, p2, M1, M2.

    Inputs:
    - K1: Numpy array of shape (3,3) giving camera instrinsic matrix for img1
    - K2: Numpy array of shape (3,3) giving camera instrinsic matrix for img2
    - F: Numpy array of shape (3,3) giving the fundamental matrix F
    - pts1: Numpy array of shape (N,2) giving image coordinates in img1
    - pts2: Numpy array of shape (N,2) giving image coordinates in img2

    Returns:
    - pcd: Numpy array of shape (N,4) giving the homogeneous 3D point cloud
      data
    """
    # Compute Essential Matrix: E = K2^T @ F @ K1
    E = K2.T @ F @ K1
    
    # First camera: M1 = K1[I, 0]
    I = np.eye(3)
    M1 = K1 @ np.hstack([I, np.zeros((3, 1))])  # (3, 4)
    
    # Decompose Essential Matrix to get rotation and translation
    # Returns R1, R2 (two possible rotations) and t (translation)
    R1, R2, t = cv2.decomposeEssentialMat(E)
    t = t.flatten()  # Convert from (3,1) to (3,)
    
    # Four possible camera matrices for M2:
    # M2 = K2[R1|t], K2[R1|-t], K2[R2|t], K2[R2|-t]
    M2_candidates = [
        (K2 @ np.hstack([R1, t.reshape(3, 1)]), R1, t),
        (K2 @ np.hstack([R1, -t.reshape(3, 1)]), R1, -t),
        (K2 @ np.hstack([R2, t.reshape(3, 1)]), R2, t),
        (K2 @ np.hstack([R2, -t.reshape(3, 1)]), R2, -t)
    ]
    
    # Test each candidate and pick the one with most points in front of both cameras
    best_pcd = None
    best_count = -1
    
    # Prepare points for triangulation (cv2.triangulatePoints expects (2, N))
    pts1_t = pts1.T.astype(np.float32)  # (2, N)
    pts2_t = pts2.T.astype(np.float32)  # (2, N)
    
    for M2, R_used, t_used in M2_candidates:
        # Triangulate points using OpenCV
        pcd_hom = cv2.triangulatePoints(M1, M2, pts1_t, pts2_t)  # (4, N)
        pcd_hom = pcd_hom.T  # (N, 4) - each row is [X, Y, Z, W]
        
        # Dehomogenize to get 3D points in world frame
        pcd_3d = dehomogenize(pcd_hom)  # (N, 3)
        
        # Check how many points are in front of both cameras
        # Camera 1: M1 = K1[I|0], so camera 1 is at origin
        # Points in camera 1 frame: same as world frame, check z > 0
        in_front_cam1 = pcd_3d[:, 2] > 0  # z > 0 in camera 1/world frame
        
        # Camera 2: transform points to camera 2 frame
        # For M2 = K2[R|t], a point X in world coordinates transforms to camera frame as:
        # X_cam2 = R @ X + t
        pcd_cam2 = (R_used @ pcd_3d.T).T + t_used  # (N, 3)
        
        # Points in front of camera 2: z > 0 in camera 2 frame
        in_front_cam2 = pcd_cam2[:, 2] > 0  # z > 0 in camera 2 frame
        
        # Count points in front of both cameras
        in_front_both = in_front_cam1 & in_front_cam2
        count = np.sum(in_front_both)
        
        if count > best_count:
            best_count = count
            best_pcd = pcd_hom
    
    return best_pcd


if __name__ == '__main__':
    # Get the directory of this script and construct paths relative to the repository root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'datasets', 'task23')
    output = os.path.join(script_dir, '..', 'outputs')
    
    if not os.path.exists(output):
        os.makedirs(output)

   
    names = ["reallyInwards"]  # Only process reallyInwards dataset
    
    # Store F matrices for reporting
    F_results = {}
    
    for name in names:
        print(f"\n{'='*60}")
        print(f"Processing: {name}")
        print('='*60)

        # load the information
        img1_path = os.path.join(data_dir, name, "im1.png")
        img2_path = os.path.join(data_dir, name, "im2.png")
        data_path = os.path.join(data_dir, name, "data.npz")
        
        if not os.path.exists(img1_path) or not os.path.exists(img2_path) or not os.path.exists(data_path):
            print(f"Skipping {name} - missing files")
            continue
            
        img1 = cv2.imread(img1_path)
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2 = cv2.imread(img2_path)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        data = np.load(data_path)
        pts1 = data['pts1'].astype(float)
        pts2 = data['pts2'].astype(float)
        K1 = data['K1']
        K2 = data['K2']
        shape = img1.shape

        # Compute fundamental matrix using our implementation
        F = find_fundamental_matrix(shape, pts1, pts2)
        
        # Compare with OpenCV's implementation
        FCheck, _ = cv2.findFundamentalMat(pts1, pts2, cv2.FM_8POINT)
        
        print(f"\nOur F matrix:")
        print(F)
        print(f"\nOpenCV F matrix:")
        print(FCheck)
        print(f"\nDifference (Frobenius norm): {np.linalg.norm(F - FCheck):.6f}")
        
        # Normalize F so that F[2,2] = 1 for reporting
        if F[2, 2] != 0:
            F_normalized = F / F[2, 2]
            print(f"\nF normalized (F[2,2]=1):")
            print(F_normalized)
            F_results[name] = F_normalized
        else:
            print(f"\nWarning: F[2,2] is zero, cannot normalize")
            F_results[name] = F
        
        # Compute epipoles
        e1, e2 = compute_epipoles(F)
        print(f"\nEpipole e1 (image 1): {e1}")
        print(f"Epipole e2 (image 2): {e2}")
        
        # Verify epipoles: e2@F and F@e1 should be close to [0,0,0]
        check1 = F @ e1
        check2 = e2 @ F
        print(f"\nVerification: F @ e1 = {check1} (should be ~[0,0,0])")
        print(f"Verification: e2 @ F = {check2} (should be ~[0,0,0])")
        
        # Generate epipolar line visualizations for specific datasets
        if name in ['temple', 'reallyInwards', 'xtrans']:
            epipolar_filename = os.path.join(output, f"{name}_epipolar_lines.png")
            draw_epipolar(img1, img2, F, pts1, pts2, e1, e2, epipolar_filename)
            print(f"Saved epipolar lines visualization: {epipolar_filename}")
        
        # Save images with epipoles for reallyInwards and xtrans
        if name in ['reallyInwards', 'xtrans']:
            epipole_filename = os.path.join(output, f"{name}_epipoles.png")
            draw_epipolar(img1, img2, F, pts1, pts2, e1, e2, epipole_filename)
            print(f"Saved epipole visualization: {epipole_filename}")
        
        # Compute Essential Matrix and triangulation for reallyInwards
        if name == 'reallyInwards':
            # Compute Essential Matrix: E = K2^T @ F @ K1
            E = K2.T @ F @ K1
            print(f"\n{'='*60}")
            print(f"Essential Matrix E for {name}:")
            print(f"{'='*60}")
            print(E)
            print(f"\nE computed as: E = K2^T @ F @ K1")
            
            # Perform triangulation
            pcd = find_triangulation(K1, K2, F, pts1, pts2)
            print(f"\nTriangulated {pcd.shape[0]} 3D points")
            print(f"Point cloud shape: {pcd.shape}")
            
            # Visualize point cloud (dehomogenize first)
            pcd_3d = dehomogenize(pcd)  # (N, 3)
            pcd_filename = os.path.join(output, f"{name}_pointcloud.png")
            visualize_pcd(pcd_3d.T, pcd_filename)  # visualize_pcd expects (3, N)
            print(f"Saved point cloud visualization: {pcd_filename}")
    
    # Report F (normalized so F[2,2]=1) for temple, ztrans, and xtrans
    print(f"\n{'='*60}")
    print("Fundamental Matrices")
    print('='*60)
    for dataset_name in ['temple', 'ztrans', 'xtrans']:
        if dataset_name in F_results:
            print(f"\n{dataset_name}:")
            print(F_results[dataset_name])
        else:
            print(f"\n{dataset_name}: Not found in results")
