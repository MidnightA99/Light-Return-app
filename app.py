import streamlit as st
import plotly.graph_objects as go
import numpy as np

# ==========================================
# 1. YOUR RAY TRACER MODEL (Corrected Math)
# ==========================================
class HomeTheaterRayTracer:
    def __init__(self, room_dims, screen_size, projector_pos, viewer_pos,
                 surface_reflectances, screen_gain=1.0, max_bounces=10, num_rays=10000):
        self.L, self.W, self.H = room_dims
        self.screen_w, self.screen_h = screen_size
        self.projector_pos = np.array(projector_pos)
        self.viewer_pos = np.array(viewer_pos)
        self.reflectances = surface_reflectances
        self.screen_gain = screen_gain
        self.max_bounces = max_bounces
        self.num_rays = num_rays
        self.screen_center = np.array([0, self.W/2, self.H/2])
        self.screen_normal = np.array([1, 0, 0])

    def generate_screen_points(self, n_points):
        y = np.random.uniform(self.W/2 - self.screen_w/2, self.W/2 + self.screen_w/2, n_points)
        z = np.random.uniform(self.H/2 - self.screen_h/2, self.H/2 + self.screen_h/2, n_points)
        x = np.zeros(n_points)
        return np.column_stack([x, y, z])

    def lambertian_direction(self, normal, n_dirs):
        phi = np.random.uniform(0, 2*np.pi, n_dirs)
        u = np.random.uniform(0, 1, n_dirs)
        cos_theta = np.sqrt(u)
        sin_theta = np.sqrt(1 - cos_theta**2)
        if abs(normal[0]) > 0.99: tangent = np.array([0, 1, 0])
        else: tangent = np.cross(normal, [1, 0, 0])
        tangent = tangent / np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        directions = (cos_theta[:, np.newaxis] * normal[np.newaxis, :] +
                     sin_theta[:, np.newaxis] * np.cos(phi)[:, np.newaxis] * tangent[np.newaxis, :] +
                     sin_theta[:, np.newaxis] * np.sin(phi)[:, np.newaxis] * bitangent[np.newaxis, :])
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def ray_box_intersect(self, origins, directions, t_max=100):
        """Find intersection of rays with room surfaces (Fully Vectorized)"""
        n_rays = len(origins)
        t_hit = np.full(n_rays, t_max)
        hit_normal = np.zeros((n_rays, 3))
        hit_surface = np.full(n_rays, '', dtype=object)
        
        # Face x=0 (screen wall)
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, -origins[:, 0] / np.where(valid, directions[:, 0], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 0] < 0)
        y_hit = origins[mask, 1] + t[mask] * directions[mask, 1]
        z_hit = origins[mask, 2] + t[mask] * directions[mask, 2]
        on_screen = (y_hit >= self.W/2 - self.screen_w/2) & (y_hit <= self.W/2 + self.screen_w/2) & \
                   (z_hit >= self.H/2 - self.screen_h/2) & (z_hit <= self.H/2 + self.screen_h/2)
        idx = np.where(mask)[0]
        screen_idx = idx[on_screen]
        wall_idx = idx[~on_screen]
        t_hit[screen_idx] = t[mask][on_screen]
        hit_normal[screen_idx] = [1, 0, 0]
        hit_surface[screen_idx] = 'screen'
        t_hit[wall_idx] = t[mask][~on_screen]
        hit_normal[wall_idx] = [1, 0, 0]
        hit_surface[wall_idx] = 'wall'
        
        # Face x=L (back wall)
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, (self.L - origins[:, 0]) / np.where(valid, directions[:, 0], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 0] > 0)
        t_hit[mask] = t[mask]
        hit_normal[mask] = [-1, 0, 0]
        hit_surface[mask] = 'wall'
        
        # Face y=0 (left wall)
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, -origins[:, 1] / np.where(valid, directions[:, 1], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 1] < 0)
        t_hit[mask] = t[mask]
        hit_normal[mask] = [0, 1, 0]
        hit_surface[mask] = 'wall'
        
        # Face y=W (right wall)
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, (self.W - origins[:, 1]) / np.where(valid, directions[:, 1], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 1] > 0)
        t_hit[mask] = t[mask]
        hit_normal[mask] = [0, -1, 0]
        hit_surface[mask] = 'wall'
        
        # Face z=0 (floor)
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, -origins[:, 2] / np.where(valid, directions[:, 2], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 2] < 0)
        t_hit[mask] = t[mask]
        hit_normal[mask] = [0, 0, 1]
        hit_surface[mask] = 'floor'
        
        # Face z=H (ceiling)
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, (self.H - origins[:, 2]) / np.where(valid, directions[:, 2], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 2] > 0)
        t_hit[mask] = t[mask]
        hit_normal[mask] = [0, 0, -1]
        hit_surface[mask] = 'ceiling'
        
        hit_points = origins + t_hit[:, np.newaxis] * directions
        return hit_points, hit_normal, hit_surface, t_hit

    def trace_rays(self):
        origins = self.generate_screen_points(self.num_rays)
        directions = self.lambertian_direction(self.screen_normal, self.num_rays)
        weights = np.full(self.num_rays, self.reflectances['screen'] * self.screen_gain)
        active = np.ones(self.num_rays, dtype=bool)
        total_light_on_screen = np.zeros(self.num_rays)
        
        for bounce in range(self.max_bounces):
            if not np.any(active): break
            act_origins, act_directions, act_weights = origins[active], directions[active], weights[active]
            hit_points, hit_normals, hit_surfaces, _ = self.ray_box_intersect(act_origins, act_directions)
            
            screen_mask = hit_surfaces == 'screen'
            active_indices = np.where(active)[0]
            total_light_on_screen[active_indices[screen_mask]] += act_weights[screen_mask]
            active[active_indices[screen_mask]] = False
            
            continue_mask = ~screen_mask
            if not np.any(continue_mask): break
            
            cont_origins = hit_points[continue_mask]
            cont_normals = hit_normals[continue_mask]
            cont_surfaces = hit_surfaces[continue_mask]
            cont_weights = act_weights[continue_mask].copy()
            
            for surface in ['wall', 'ceiling', 'floor']:
                mask = cont_surfaces == surface
                cont_weights[mask] *= self.reflectances.get(surface, 0.1)
                
            new_directions = np.zeros_like(cont_origins)
            for i, normal in enumerate(cont_normals):
                new_directions[i] = self.lambertian_direction(normal, 1)[0]
                
            cont_indices = active_indices[continue_mask]
            origins[cont_indices], directions[cont_indices], weights[cont_indices] = cont_origins, new_directions, cont_weights
            
        return np.mean(total_light_on_screen), np.sum(total_light_on_screen)

# ==========================================
# 2. THE VISUAL INTERFACE (Streamlit + Plotly)
# ==========================================
st.set_page_config(page_title="Home Theater 3D Tracer", layout="wide")
st.title("🎬 3D Home Theater Light Tracer")
st.markdown("Use the sliders on the left to change your room. Swipe the 3D model to rotate it!")

# --- SIDEBAR: Parameter Change Window ---
with st.sidebar:
    st.header("⚙️ Room Dimensions (m)")
    L = st.slider("Length", 3.0, 10.0, 4.5, 0.1)
    W = st.slider("Width", 2.0, 8.0, 3.6, 0.1)
    H = st.slider("Height", 2.0, 4.0, 2.7, 0.1)
    
    st.header("📺 Screen Size (m)")
    sw = st.slider("Width", 1.0, 4.0, 2.4, 0.1)
    sh = st.slider("Height", 0.5, 2.5, 1.35, 0.05)
    
    st.header("🎨 Surface Reflectance (0=Black, 1=White)")
    wall_ref = st.slider("Walls", 0.0, 0.8, 0.15, 0.01)
    ceil_ref = st.slider("Ceiling", 0.0, 0.9, 0.10, 0.01)
    floor_ref = st.slider("Floor", 0.0, 0.5, 0.08, 0.01)
    gain = st.slider("Screen Gain", 0.5, 2.5, 1.0, 0.1)
    
    st.header("🚀 Simulation Speed")
    rays = st.slider("Ray Count", 1000, 20000, 5000, 1000, help="Lower this if your phone gets hot!")
    
    run_sim = st.button("🔄 Run Simulation", type="primary", use_container_width=True)

# --- MAIN AREA: 3D View ---
fig = go.Figure()

# 1. Draw Room Wireframe
v = [[0,0,0], [L,0,0], [L,W,0], [0,W,0], [0,0,H], [L,0,H], [L,W,H], [0,W,H]]
e = [(0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)]
for i, j in e:
    fig.add_trace(go.Scatter3d(x=[v[i][0], v[j][0]], y=[v[i][1], v[j][1]], z=[v[i][2], v[j][2]], 
                               mode='lines', line=dict(color='gray', width=2), hoverinfo='skip'))

# 2. Draw Screen
y1, y2 = W/2 - sw/2, W/2 + sw/2
z1, z2 = H/2 - sh/2, H/2 + sh/2
fig.add_trace(go.Mesh3d(x=[0, 0, 0, 0], y=[y1, y2, y2, y1], z=[z1, z1, z2, z2],
                        i=[0, 0], j=[1, 2], k=[2, 3],
                        color='lightblue', opacity=0.8, name='Screen'))

# 3. Draw Projector & Viewer
proj_pos = (L * 0.75, W/2, H * 0.85)
view_pos = (L * 0.75, W/2, H * 0.45)
fig.add_trace(go.Scatter3d(x=[proj_pos[0]], y=[proj_pos[1]], z=[proj_pos[2]], mode='markers', 
                           marker=dict(size=6, color='red', symbol='diamond'), name='Projector'))
fig.add_trace(go.Scatter3d(x=[view_pos[0]], y=[view_pos[1]], z=[view_pos[2]], mode='markers', 
                           marker=dict(size=6, color='green'), name='Viewer'))

# Format 3D Layout for Mobile Touch
fig.update_layout(
    scene=dict(xaxis_title='Length (X)', yaxis_title='Width (Y)', zaxis_title='Height (Z)',
               aspectmode='cube', camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))),
    margin=dict(l=0, r=0, t=30, b=0),
    height=500
)
st.plotly_chart(fig, use_container_width=True)

# --- RUN SIMULATION ---
if run_sim:
    with st.spinner("Tracing rays... (Hold on, your phone is doing math!)"):
        tracer = HomeTheaterRayTracer(
            room_dims=(L, W, H), screen_size=(sw, sh),
            projector_pos=proj_pos, viewer_pos=view_pos,
            surface_reflectances={'screen': 1.0, 'wall': wall_ref, 'ceiling': ceil_ref, 'floor': floor_ref},
            screen_gain=gain, max_bounces=10, num_rays=rays
        )
        avg_ratio, total_ret = tracer.trace_rays()
        
    st.success("Simulation Complete!")
    c1, c2 = st.columns(2)
    c1.metric("Light Return Ratio", f"{avg_ratio*100:.3f} %", help="Lower is better. This is ambient light washing out your blacks.")
    c2.metric("Total Light Returned", f"{total_ret:.1f}")
