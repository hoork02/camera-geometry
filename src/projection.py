import numpy as np
import os
import geometry


def find_projection(pts2d, pts3d):
    """
    Computes camera projection matrix M that goes from world 3D coordinates
    to 2D image coordinates.

    [u v 1]^T === M [x y z 1]^T

    Where (u,v) are the 2D image coordinates and (x,y,z) are the world 3D
    coordinates

    Inputs:
    - pts2d: Numpy array of shape (N,2) giving 2D image coordinates
    - pts3d: Numpy array of shape (N,3) giving 3D world coordinates

    Returns:
    - P: Numpy array of shape (3,4) giving the camera projection matrix P

    """
    # Convert to homogeneous coordinates
    N = pts2d.shape[0]
    pts2d_hom = utils.homogenize(pts2d)  # (N, 3)
    pts3d_hom = utils.homogenize(pts3d)  # (N, 4)
    
    # Build the constraint matrix A for DLT
    # For each point: u * (M[2] @ X) = M[0] @ X and v * (M[2] @ X) = M[1] @ X
    # This gives: M[0] @ X - u * (M[2] @ X) = 0 and M[1] @ X - v * (M[2] @ X) = 0
    # Rearranged: [X^T, 0^T, -u*X^T] @ m = 0 and [0^T, X^T, -v*X^T] @ m = 0
    # where m is the flattened M matrix (12 elements)
    
    A = np.zeros((2 * N, 12))
    
    for i in range(N):
        X = pts3d_hom[i]  # (4,)
        u, v, w = pts2d_hom[i]  # w should be 1
        
        # First constraint: M[0] @ X - u * (M[2] @ X) = 0
        # [X^T, 0^T, 0^T, 0^T, -u*X^T]
        A[2*i, 0:4] = X
        A[2*i, 8:12] = -u * X
        
        # Second constraint: M[1] @ X - v * (M[2] @ X) = 0
        # [0^T, X^T, 0^T, 0^T, -v*X^T]
        A[2*i+1, 4:8] = X
        A[2*i+1, 8:12] = -v * X
    
    # Solve using SVD: find the null space of A
    # The solution is the right singular vector corresponding to the smallest singular value
    U, s, Vt = np.linalg.svd(A)
    m = Vt[-1, :]  # Last row of V^T (corresponds to smallest singular value)
    
    # Reshape to 3x4 matrix
    M = m.reshape(3, 4)
    
    return M


if __name__ == '__main__':
    # Get the directory of this script and construct paths relative to the repository root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'datasets', 'task1')
    
    pts2d = np.loadtxt(os.path.join(data_dir, "pts2d.txt"))
    pts3d = np.loadtxt(os.path.join(data_dir, "pts3d.txt"))

    
    """
    data = np.load("task23/ztrans/data.npz")
    pts2d = data['pts1']
    pts3d = data['pts1_3D']
    """
    
    # Compute projection matrix M
    M = find_projection(pts2d, pts3d)
    
    # Report M
    print("Projection Matrix M:")
    print(M)
    print()
    
    # Compute average distance between projected points and actual 2D points
    pts3d_hom = utils.homogenize(pts3d)  # (N, 4)
    projected_hom = (M @ pts3d_hom.T).T  # (N, 3) - each row is [u, v, w]
    projected_2d = utils.dehomogenize(projected_hom)  # (N, 2) - dehomogenized
    
    # Compute Euclidean distances in image plane
    distances = np.linalg.norm(projected_2d - pts2d, axis=1)
    avg_distance = np.mean(distances)
    
    print(f"Average distance in image plane: {avg_distance:.6f} pixels")
    print(f"Individual distances (first 5): {distances[:5]}")

