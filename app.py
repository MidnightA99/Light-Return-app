import streamlit as st
import plotly.graph_objects as go
import numpy as np

# ==========================================
# 1. UPGRADED RAY TRACER (True Culprit Tracking)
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
        self.eye_radius = 0.15  
        
        self.res = 15
        self.heatmaps = {
            'back_wall': np.zeros((self.res, self.res)),
            'left_wall': np.zeros((self.res, self.res)),
            'right_wall': np.zeros((self.res, self.res)),
            'floor': np.zeros((self.res, self.res)),
            'ceiling': np.zeros((self.res, self.res))
        }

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
        n_rays = len(origins)
        t_hit = np.full(n_rays, t_max)
        hit_normal = np.zeros((n_rays, 3))
        hit_surface = np.full(n_rays, '', dtype=object)
        
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, -origins[:, 0] / np.where(valid, directions[:, 0], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 0] < 0)
        y_hit = origins[mask, 1] + t[mask] * directions[mask, 1]
        z_hit = origins[mask, 2] + t[mask] * directions[mask, 2]
        on_screen = (y_hit >= self.W/2 - self.screen_w/2) & (y_hit <= self.W/2 + self.screen_w/2) & \
                   (z_hit >= self.H/2 - self.screen_h/2) & (z_hit <= self.H/2 + self.screen_h/2)
        idx = np.where(mask)[0]
        screen_idx = idx[on_screen]; wall_idx = idx[~on_screen]
        t_hit[screen_idx] = t[mask][on_screen]; hit_normal[screen_idx] = [1, 0, 0]; hit_surface[screen_idx] = 'screen'
        t_hit[wall_idx] = t[mask][~on_screen]; hit_normal[wall_idx] = [1, 0, 0]; hit_surface[wall_idx] = 'wall'
        
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, (self.L - origins[:, 0]) / np.where(valid, directions[:, 0], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 0] > 0)
        t_hit[mask] = t[mask]; hit_normal[mask] = [-1, 0, 0]; hit_surface[mask] = 'wall'
        
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, -origins[:, 1] / np.where(valid, directions[:, 1], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 1] < 0)
        t_hit[mask] = t[mask]; hit_normal[mask] = [0, 1, 0]; hit_surface[mask] = 'wall'
        
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, (self.W - origins[:, 1]) / np.where(valid, directions[:, 1], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 1] > 0)
        t_hit[mask] = t[mask]; hit_normal[mask] = [0, -1, 0]; hit_surface[mask] = 'wall'
        
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, -origins[:, 2] / np.where(valid, directions[:, 2], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 2] < 0)
        t_hit[mask] = t[mask]; hit_normal[mask] = [0, 0, 1]; hit_surface[mask] = 'floor'
        
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, (self.H - origins[:, 2]) / np.where(valid, directions[:, 2], 1), t_max)
        mask = valid & (t > 1e-6) & (t < t_hit) & (directions[:, 2] > 0)
        t_hit[mask] = t[mask]; hit_normal[mask] = [0, 0, -1]; hit_surface[mask] = 'ceiling'
        
        hit_points = origins + t_hit[:, np.newaxis] * directions
        return hit_points, hit_normal, hit_surface, t_hit

    def trace_rays(self):
        origins = self.generate_screen_points(self.num_rays)
        directions = self.lambertian_direction(self.screen_normal, self.num_rays)
        weights = np.full(self.num_rays, self.reflectances['screen'] * self.screen_gain)
        active = np.ones(self.num_rays, dtype=bool)
        total_light_on_screen = np.zeros(self.num_rays)
        viewer_glare = 0.0
        
        # NEW: Track the LAST wall hit for each ray to find the true "culprits"
        last_wall_hit = np.zeros((self.num_rays, 3))
        last_wall_normal = np.zeros((self.num_rays, 3))
        
        for bounce in range(self.max_bounces):
            if not np.any(active): break
            act_origins, act_directions, act_weights = origins[active], directions[active], weights[active]
            hit_points, hit_normals, hit_surfaces, _ = self.ray_box_intersect(act_origins, act_directions)
            
            active_indices = np.where(active)[0]
            
            # --- VIEWER GLARE ---
            V = self.viewer_pos
            P1, P2 = act_origins, hit_points
            line_vec = P2 - P1
            pt_vec = V - P1
            line_len_sq = np.sum(line_vec**2, axis=1)
            safe_mask = line_len_sq > 1e-10
            t = np.zeros(len(P1))
            t[safe_mask] = np.sum(pt_vec[safe_mask] * line_vec[safe_mask], axis=1) / line_len_sq[safe_mask]
            t = np.clip(t, 0, 1)
            closest = P1 + t[:, np.newaxis] * line_vec
            dist_sq = np.sum((V - closest)**2, axis=1)
            hit_mask = dist_sq < (self.eye_radius**2)
            viewer_glare += np.sum(act_weights[hit_mask])

            # --- SCREEN RETURN (THE CULPRIT TRACKER) ---
            screen_mask = hit_surfaces == 'screen'
            if np.any(screen_mask):
                returned_weights = act_weights[screen_mask]
                total_light_on_screen[active_indices[screen_mask]] += returned_weights
                
                # Where did these rays come from? (The last wall they bounced off)
                culprit_pts = last_wall_hit[active_indices[screen_mask]]
                culprit_norms = last_wall_normal[active_indices[screen_mask]]
                
                # Add to heatmaps ONLY for the walls that actually returned light to the screen
                m = culprit_norms[:, 0] < -0.5
                if np.any(m):
                    u = np.clip((culprit_pts[m, 1] / self.W * self.res).astype(int), 0, self.res-1)
                    v = np.clip((culprit_pts[m, 2] / self.H * self.res).astype(int), 0, self.res-1)
                    np.add.at(self.heatmaps['back_wall'], (v, u), returned_weights[m])
                    
                m = culprit_norms[:, 1] > 0.5
                if np.any(m):
                    u = np.clip((culprit_pts[m, 0] / self.L * self.res).astype(int), 0, self.res-1)
                    v = np.clip((culprit_pts[m, 2] / self.H * self.res).astype(int), 0, self.res-1)
                    np.add.at(self.heatmaps['left_wall'], (v, u), returned_weights[m])
                    
                m = culprit_norms[:, 1] < -0.5
                if np.any(m):
                    u = np.clip((culprit_pts[m, 0] / self.L * self.res).astype(int), 0, self.res-1)
                    v = np.clip((culprit_pts[m, 2] / self.H * self.res).astype(int), 0, self.res-1)
                    np.add.at(self.heatmaps['right_wall'], (v, u), returned_weights[m])
                    
                m = culprit_norms[:, 2] > 0.5
                if np.any(m):
                    u = np.clip((culprit_pts[m, 0] / self.L * self.res).astype(int), 0, self.res-1)
                    v = np.clip((culprit_pts[m, 1] / self.W * self.res).astype(int), 0, self.res-1)
                    np.add.at(self.heatmaps['floor'], (v, u), returned_weights[m])
                    
                m = culprit_norms[:, 2] < -0.5
                if np.any(m):
                    u = np.clip((culprit_pts[m, 0] / self.L * self.res).astype(int), 0, self.res-1)
                    v = np.clip((culprit_pts[m, 1] / self.W * self.res).astype(int), 0, self.res-1)
                    np.add.at(self.heatmaps['ceiling'], (v, u), returned_weights[m])

            # --- UPDATE LAST WALL HIT FOR CONTINUING RAYS ---
            continue_mask = ~screen_mask
            if not np.any(continue_mask): break
            
            cont_origins = hit_points[continue_mask]
            cont_normals = hit_normals[continue_mask]
            cont_surfaces = hit_surfaces[continue_mask]
            cont_weights = act_weights[continue_mask].copy()
            
            # Record the wall hit for the next bounce
            cont_indices = active_indices[continue_mask]
            last_wall_hit[cont_indices] = cont_origins
            last_wall_normal[cont_indices] = cont_normals
            
            for surface in ['wall', 'ceiling', 'floor']:
                mask = cont_surfaces == surface
                cont_weights[mask] *= self.reflectances.get(surface, 0.1)
                
            new_directions = np.zeros_like(cont_origins)
            for i, normal in enumerate(cont_normals):
                new_directions[i] = self.lambertian_direction(normal, 1)[0]
                
            origins[cont_indices], directions[cont_indices], weights[cont_indices] = cont_origins, new_directions, cont_weights
            
        return {
            'avg_screen_return': np.mean(total_light_on_screen),
            'total_screen_return': np.sum(total_light_on_screen),
            'avg_viewer_glare': viewer_glare / self.num_rays,
            'total_viewer_glare': viewer_glare
        }

# ==========================================
# 2. HELPER FUNCTION FOR 3D HOTSPOTS
# ==========================================
def generate_hotspot_traces(heatmaps, L, W, H, res):
    custom_colorscale = [
        [0.0, "#0a0014"], [0.2, "#3b0066"], [0.5, "#d94b00"], [0.8, "#ff9900"], [1.0, "#ffff00"]
    ]
    all_heat = np.concatenate([hm.flatten() for hm in heatmaps.values()])
    max_val = np.max(all_heat) if np.max(all_heat) > 0 else 1.0

    traces = []
    def add_trace(name, X, Y, Z, C):
        traces.append(go.Scatter3d(
            x=X.flatten(), y=Y.flatten(), z=Z.flatten(),
            mode='markers',
            marker=dict(
                size=6, color=C.flatten(), colorscale=custom_colorscale,
                cmin=0, cmax=max_val, opacity=0.9, 
                colorbar=dict(title="Return Energy", x=1.02, len=0.75)
            ),
            name=name, hoverinfo='skip'
        ))

    y = np.linspace(0, W, res); z = np.linspace(0, H, res)
    Y, Z = np.meshgrid(y, z); X = np.full_like(Y, L - 0.02)
    add_trace('Back Wall', X, Y, Z, heatmaps['back_wall'])

    x = np.linspace(0, L, res); z = np.linspace(0, H, res)
    X, Z = np.meshgrid(x, z); Y = np.full_like(X, 0.02)
    add_trace('Left Wall', X, Y, Z, heatmaps['left_wall'])

    Y = np.full_like(X, W - 0.02)
    add_trace('Right Wall', X, Y, Z, heatmaps['right_wall'])

    x = np.linspace(0, L, res); y = np.linspace(0, W, res)
    X, Y = np.meshgrid(x, y); Z = np.full_like(X, 0.02)
    add_trace('Floor', X, Y, Z, heatmaps['floor'])

    Z = np.full_like(X, H - 0.02)
    add_trace('Ceiling', X, Y, Z, heatmaps['ceiling'])

    return traces

# ==========================================
# 3. THE VISUAL INTERFACE
# ==========================================
st.set_page_config(page_title="Home Theater 3D Tracer", layout="wide")
st.title("🎬 3D Home Theater Light Tracer")
st.markdown("Use the sliders to change your room. Swipe the 3D model to rotate it!")

with st.sidebar:
    st.header("⚙️ Room Dimensions (m)")
    L = st.slider("Length", 3.0, 10.0, 4.5, 0.1)
    W = st.slider("Width", 2.0, 8.0, 3.6, 0.1)
    H = st.slider("Height", 2.0, 4.0, 2.7, 0.1)
    
    st.header("📺 Screen Size (m)")
    sw = st.slider("Width", 1.0, 4.0, 2.4, 0.1)
    sh = st.slider("Height", 0.5, 2.5, 1.35, 0.05)
    
    st.header("🎨 Surface Reflectance")
    wall_ref = st.slider("Walls", 0.0, 0.8, 0.15, 0.01)
    ceil_ref = st.slider("Ceiling", 0.0, 0.9, 0.10, 0.01)
    floor_ref = st.slider("Floor", 0.0, 0.5, 0.08, 0.01)
    gain = st.slider("Screen Gain", 0.5, 2.5, 1.0, 0.1)
    
    st.header("👁️ Viewer Glare Settings")
    eye_radius = st.slider("Viewer Eye Radius (m)", 0.05, 0.30, 0.15, 0.01)
    include_glare = st.checkbox("Include Viewer Glare in Total", value=False)
    
    st.header("🚀 Simulation & View")
    rays = st.slider("Ray Count", 1000, 20000, 5000, 1000)
    show_hotspots = st.checkbox("🔥 Show True Culprit Hot Spots", value=True)
    
    run_sim = st.button("🔄 Run Simulation", type="primary", use_container_width=True)

fig = go.Figure()

v = [[0,0,0], [L,0,0], [L,W,0], [0,W,0], [0,0,H], [L,0,H], [L,W,H], [0,W,H]]
e = [(0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)]
for i, j in e:
    fig.add_trace(go.Scatter3d(x=[v[i][0], v[j][0]], y=[v[i][1], v[j][1]], z=[v[i][2], v[j][2]], 
                               mode='lines', line=dict(color='gray', width=2), hoverinfo='skip'))

y1, y2 = W/2 - sw/2, W/2 + sw/2
z1, z2 = H/2 - sh/2, H/2 + sh/2
fig.add_trace(go.Mesh3d(x=[0, 0, 0, 0], y=[y1, y2, y2, y1], z=[z1, z1, z2, z2],
                        i=[0, 0], j=[1, 2], k=[2, 3],
                        color='lightblue', opacity=0.8, name='Screen'))

proj_pos = (L * 0.75, W/2, H * 0.85)
view_pos = (L * 0.75, W/2, H * 0.45)
fig.add_trace(go.Scatter3d(x=[proj_pos[0]], y=[proj_pos[1]], z=[proj_pos[2]], mode='markers', 
                           marker=dict(size=6, color='red', symbol='diamond'), name='Projector'))
fig.add_trace(go.Scatter3d(x=[view_pos[0]], y=[view_pos[1]], z=[view_pos[2]], mode='markers', 
                           marker=dict(size=6, color='green'), name='Viewer'))

if run_sim:
    with st.spinner("Tracing rays & finding true culprits..."):
        tracer = HomeTheaterRayTracer(
            room_dims=(L, W, H), screen_size=(sw, sh),
            projector_pos=proj_pos, viewer_pos=view_pos,
            surface_reflectances={'screen': 1.0, 'wall': wall_ref, 'ceiling': ceil_ref, 'floor': floor_ref},
            screen_gain=gain, max_bounces=10, num_rays=rays
        )
        tracer.eye_radius = eye_radius
        res = tracer.trace_rays()
        
        st.session_state['results'] = (
            res['avg_screen_return'], res['total_screen_return'],
            res['avg_viewer_glare'], res['total_viewer_glare']
        )
        st.session_state['heatmaps'] = tracer.heatmaps
        st.session_state['room_dims'] = (L, W, H)

if 'results' in st.session_state:
    avg_screen, total_screen, avg_glare, total_glare = st.session_state['results']
    
    st.success("Simulation Complete!")
    c1, c2, c3 = st.columns(3)
    c1.metric("Screen Return", f"{avg_screen*100:.3f} %")
    c2.metric("Viewer Glare", f"{avg_glare*100:.3f} %")
    
    if include_glare:
        total_ratio = avg_screen + avg_glare
        c3.metric("Total Impact", f"{total_ratio*100:.3f} %")
    else:
        c3.metric("Total Impact", f"{avg_screen*100:.3f} %")
    
    if show_hotspots:
        L_s, W_s, H_s = st.session_state['room_dims']
        hotspot_traces = generate_hotspot_traces(st.session_state['heatmaps'], L_s, W_s, H_s, 15)
        for t in hotspot_traces:
            fig.add_trace(t)
            
    st.info("💡 **True Culprit Map:** This heatmap now strictly shows the exact zones on your walls that are **actively feeding light back to the screen**. The bright yellow zones are the exact spots you need to treat with dark paint or acoustic panels to fix your contrast!")

fig.update_layout(
    scene=dict(xaxis_title='Length (X)', yaxis_title='Width (Y)', zaxis_title='Height (Z)',
               aspectmode='cube', camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))),
    margin=dict(l=0, r=0, t=30, b=0),
    height=600
)
st.plotly_chart(fig, use_container_width=True)
