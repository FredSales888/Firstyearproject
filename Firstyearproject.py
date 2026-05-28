import numpy as np
import heapq
import trimesh
import math
from collections import defaultdict
from scipy.spatial import KDTree
from itertools import combinations

#1. Files used and changes

#Set distinct paths for the two poses
pose_a_path = 'Pose_A.obj'
pose_b_path = 'Pose_B.obj'

#Select every n-th vertex as a landmark.
step_size = 10

#Number of nearest landmark candidates to consider per vertex.
n_closest = 3

#Output filename for the reconstructed mesh
output_filename = 'Pose_B_10step.obj'



#2. Functions for cleaning the mesh and building the graph


def clean_mesh(mesh):
    #Makes sure the mesh is the only watertight model
    mesh.remove_unreferenced_vertices()
    components = mesh.split(only_watertight=False)
    
    if len(components) > 1:
        #Measures the size of each component (not connected)
        sizes = [len(c.vertices) for c in components]
        #Finds the largest component (By amount of vertices)
        max_idx = sizes.index(max(sizes))
        #Chooses that component
        mesh = components[max_idx]
        
    return mesh


def build_adjacency(mesh):
    #Builds an adjacency list that is used as a graph
    graph = defaultdict(list)
    #Translates the vertex coordinates into tuples that python can handle
    vertices_list = mesh.vertices.tolist()
    #Checks each edge but never twice.
    for v1, v2 in mesh.edges_unique:
        #Find weight of each edge by euclidean norms, and assigns them to both
        #vertices dictionary 
        w = float(math.dist(vertices_list[v1], vertices_list[v2]))
        graph[v1].append((v2, w))
        graph[v2].append((v1, w))
    return dict(graph)


#3. Dijkstra's algorithm

def dijkstra(graph, source, target):
    #Sets staring distance to 0.0.
    dist = {source: 0.0}
    #Stores vertices when they are labeled as list.
    heap = [(0.0, source)]
    #heap library makes sure lowest labeled vertice is at the
    #top of the list, and will run until none are left.
    while heap:
        d, u = heapq.heappop(heap)
        #If the target vertex is marked the function ends.
        if u == target:
            return d
        #Skips list entries that already have a shorter path
        #to the same vertex.
        if d > dist.get(u, np.inf):
            continue
        #Updates labels if the new path has a lower weight.
        for v, w in graph.get(u, []):
            nd = d + w
            #A step further, by making sure another shorter path doesn'
            #already exsist in the list
            if nd < dist.get(v, np.inf):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    #Is used incase a vertex is unreachable (Clean_mesh should avoid this)
    return np.inf


#4. Barycentric Anchor Encoding

def encode_barycentric_anchors(mesh, landmarks, n_closest):
    #Set of landmarks
    lm_set  = set(landmarks)
    #Creates a 3d graph containing only landmarks.
    kdtree  = KDTree(mesh.vertices[landmarks])
    #Creates our graph for Dijkstra.
    graph   = build_adjacency(mesh)
    
    total    = len(mesh.vertices)
    encoding = {}
    #Skips for landmark vertices
    for i in range(total):
        if i in lm_set:
            continue
        
        v = mesh.vertices[i]

        #Creates a sample size to run Dijkstra, such that the program
        #doesn't run Dijkstra on every landmark for every vertex.
        #The kdtree places the vertex into the 3d graph and takes the closest
        #landmarks by euclidean distance. 
        pool_size = min(n_closest * 7, len(landmarks))
        _, ix     = kdtree.query(v, k=pool_size)
        cands     = [landmarks[j] for j in ix]

        # Finds the geodisic distances via Dijkstra, from the source vertex to the
        #landmarks chosen and sorts them from shortest to longest.
        geo = [(lm, dijkstra(graph, i, lm)) for lm in cands]
        geo.sort(key=lambda x: x[1])

        #Takes the n_closest by geodesic distance
        top     = geo[:n_closest]
        indices = [lm for lm, _ in top]
        dists   = np.array([d for _, d in top])

        #Computes the inverse-distance weights, to create a list of barycentric coordinates.
        #First the distances are inversed then computed, such that low distance gives high weight.
        weights  = 1.0 / (dists + 1e-10)
        weights /= weights.sum()
        #The list of barycentric coordinates
        encoding[i] = {'indices': indices, 'weights': weights}            
    return encoding

#5. Mesh reconstruction


def morph_to_pose(mesh_a, encoding, landmarks, new_landmark_positions):
    #Creates a copy of all vertices in Pose A
    new_vertices = np.copy(mesh_a.vertices)
    #Creates a dictionary with all landmark indices and their position in mesh b
    lm_pos_dict  = {lm: pos for lm, pos in zip(landmarks, new_landmark_positions)}

    #Place landmarks at their known Pose B positions.
    for lm, pos in lm_pos_dict.items():
        #The copy is updated, such that each landmark has a new spatial position.
        new_vertices[lm] = pos

    #Using the encoded barycentric coordinate dictionary from the function above.
    for i, data in encoding.items():
        #Sets all non-landmark vertices to [0,0,0]
        new_pos = np.zeros(3)
        #Then calculates there new position using the saved weight and indices of
        #its corresponding anchor points.
        for idx, weight in zip(data['indices'], data['weights']):
            new_pos += weight * lm_pos_dict[idx]
        #Updates its position
        new_vertices[i] = new_pos
    #Creates a new mesh using the new coordinates but using the same faces from mesh a.
    return trimesh.Trimesh(vertices=new_vertices, faces=mesh_a.faces)


#6. Pipeline

if __name__ == "__main__":

    #1. Load meshes
    raw_mesh_a = trimesh.load(pose_a_path)
    raw_mesh_b = trimesh.load(pose_b_path)

    #2. Clean meshes
    mesh_a = clean_mesh(raw_mesh_a)
    mesh_b = clean_mesh(raw_mesh_b)

    #3. Choosing every n landmarks (step_size=n)
    landmark_indices = list(range(0, len(mesh_a.vertices), step_size))

    #4. Encode barycentric weights
    encoding = encode_barycentric_anchors(mesh_a, landmark_indices, n_closest=n_closest)

    #5. Get the same landmark positions from Pose B
    new_landmark_positions = [mesh_b.vertices[lm] for lm in landmark_indices]

    #6. Reconstruct Pose B
    morphed_mesh = morph_to_pose(mesh_a, encoding, landmark_indices, new_landmark_positions)

    #7. Error analysis
    #Create a list for all errors per vertex
    errors_list = []
    #Meassure the distance between the approaxed vertex position
    #and where it was originally in pose B
    for i in range(len(morphed_mesh.vertices)):
        p1 = morphed_mesh.vertices[i]
        p2 = mesh_b.vertices[i]
        errors_list.append(math.dist(p1, p2))

    n = len(errors_list)

    #Put all x,y,z coordinates into seperate lists
    x_coords = [v[0] for v in mesh_b.vertices]
    y_coords = [v[1] for v in mesh_b.vertices]
    z_coords = [v[2] for v in mesh_b.vertices]

    #Find min and max for each coordinate axis
    model_size_min = [min(x_coords), min(y_coords), min(z_coords)]
    model_size_max = [max(x_coords), max(y_coords), max(z_coords)]

    #Calculate how big the model is, so that the size of the
    #error is proportional to model. 
    model_size = math.dist(model_size_min, model_size_max)

    #Find the size of the error proportional to the model
    # 1e-10 prevents division-by-zero crashes
    norm_list = [err / (model_size + 1e-10) for err in errors_list]

    #Count how well each point was placed
    excellent_count  = len([val for val in norm_list if val < 0.01])
    good_count       = len([val for val in norm_list if 0.01 <= val < 0.02])
    acceptable_count = len([val for val in norm_list if 0.02 <= val < 0.05])
    poor_count       = len([val for val in norm_list if val >= 0.05])

    tiers = {
        "Excellent  (< 1% bbox)" : excellent_count,
        "Good       (< 2% bbox)" : good_count,
        "Acceptable (< 5% bbox)" : acceptable_count,
        "Poor       (>= 5% bbox)": poor_count,
    }

    #
    print(f"  Total Vertices : {n:,}")
    print(f"  Model Size : {model_size:.4f}")
    for label, count in tiers.items():
        #Prints each tier, the amount of vertices within it, and
        #the procent within each tier. 
        print(f"  {label:<30}  {count:>6,}  {count/n*100:>5.1f}")
    #8. Save result
    morphed_mesh.export(output_filename)
    print(f"Reconstructed mesh saved to '{output_filename}'.")
