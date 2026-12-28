import streamlit as st
import numpy as np

# ============================================================
# PHYSICALLY ACCURATE RAY TRACER (Fixed Vectorization)
# ============================================================
class PhysicallyAccurateRayTracer:
    """
    Physically accurate Monte Carlo path tracer with native per-surface tracking.
    Implements the rendering equation correctly.
    """
    
    def __init__(self, room_dims, screen_size, reflectances, viewer_pos, 
                 num_rays=50000, max_depth=10):
        self.L, self.W, self.H = room_dims
        self.W_s, self.H_s = screen_size
        self.viewer_pos = np.array(viewer_pos)
        self.num_rays = num_rays
        self.max_depth = max_depth
        
        self.rho = {
            'screen': reflectances['screen'],
            'left': reflectances['left'],
            'right': reflectances['right'],
            'ceiling': reflectances['ceiling'],
            'floor': reflectances.get('floor', 0.0),
            'front': reflectances.get('front', 0.0),
            'back': reflectances.get('back', 0.0)
        }
        
        self.screen_center = np.array([0, self.W/2, self.H/2])
        self.screen_normal = np.array([1, 0, 0])
    
    def generate_screen_samples(self, n_samples):
        """Generate random points on screen surface"""
        y = np.random.uniform(self.W/2 - self.W_s/2, self.W/2 + self.W_s/2, n_samples)
        z = np.random.uniform(self.H/2 - self.H_s/2, self.H/2 + self.H_s/2, n_samples)
        x = np.zeros(n_samples)
        return np.column_stack([x, y, z])
    
    def cosine_weighted_hemisphere(self, normal, n_samples):
        """
        Cosine-weighted hemisphere sampling for Lambertian BRDF.
        """
        phi = np.random.uniform(0, 2*np.pi, n_samples)
        u = np.random.uniform(0, 1, n_samples)
        
        cos_theta = np.sqrt(u)
        sin_theta = np.sqrt(1 - u)
        
        if abs(normal[0]) > 0.99:
            tangent = np.array([0, 1, 0])
        else:
            tangent = np.cross(normal, [1, 0, 0])
        tangent = tangent / np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        
        directions = (
            cos_theta[:, np.newaxis] * normal[np.newaxis, :] +
            sin_theta[:, np.newaxis] * np.cos(phi)[:, np.newaxis] * tangent[np.newaxis, :] +
            sin_theta[:, np.newaxis] * np.sin(phi)[:, np.newaxis] * bitangent[np.newaxis, :]
        )
        
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)
    
    def intersect_room(self, origins, directions):
        """
        Find intersection with room surfaces.
        Uses proper vectorized operations with division-by-zero protection.
        """
        n_rays = len(origins)
        t_min = np.full(n_rays, np.inf)
        hit_normal = np.zeros((n_rays, 3))
        surface_name = np.full(n_rays, '', dtype=object)
        
        # --- Face x=0 (front wall) ---
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, -origins[:, 0] / np.where(valid, directions[:, 0], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 0] < 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [1, 0, 0]
            surface_name[valid_idx] = 'front'
        
        # --- Face x=L (back wall) ---
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, (self.L - origins[:, 0]) / np.where(valid, directions[:, 0], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 0] > 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [-1, 0, 0]
            surface_name[valid_idx] = 'back'
        
        # --- Face y=0 (left wall) ---
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, -origins[:, 1] / np.where(valid, directions[:, 1], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 1] < 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, 1, 0]
            surface_name[valid_idx] = 'left'
        
        # --- Face y=W (right wall) ---
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, (self.W - origins[:, 1]) / np.where(valid, directions[:, 1], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 1] > 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, -1, 0]
            surface_name[valid_idx] = 'right'
        
        # --- Face z=0 (floor) ---
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, -origins[:, 2] / np.where(valid, directions[:, 2], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 2] < 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, 0, 1]
            surface_name[valid_idx] = 'floor'
        
        # --- Face z=H (ceiling) ---
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, (self.H - origins[:, 2]) / np.where(valid, directions[:, 2], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 2] > 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, 0, -1]
            surface_name[valid_idx] = 'ceiling'
        
        # --- Check for screen hits (on front wall at x=0) ---
        front_mask = surface_name == 'front'
        if np.any(front_mask):
            front_pts = origins[front_mask] + t_min[front_mask, np.newaxis] * directions[front_mask]
            on_screen = (
                (front_pts[:, 1] >= self.W/2 - self.W_s/2) & 
                (front_pts[:, 1] <= self.W/2 + self.W_s/2) &
                (front_pts[:, 2] >= self.H/2 - self.H_s/2) & 
                (front_pts[:, 2] <= self.H/2 + self.H_s/2)
            )
            screen_indices = np.where(front_mask)[0][on_screen]
            surface_name[screen_indices] = 'screen'
        
        hit_points = origins + t_min[:, np.newaxis] * directions
        return hit_points, hit_normal, surface_name, t_min
    
    def check_viewer_intersection(self, origins, hit_points):
        """Check if ray path passes through viewer's eye (sphere test)"""
        eye_radius = 0.15
        V = self.viewer_pos
        
        ray_vec = hit_points - origins
        ray_len_sq = np.sum(ray_vec**2, axis=1)
        to_viewer = V - origins
        
        safe_mask = ray_len_sq > 1e-10
        t = np.zeros(len(origins))
        t[safe_mask] = np.sum(to_viewer[safe_mask] * ray_vec[safe_mask], axis=1) / ray_len_sq[safe_mask]
        t = np.clip(t, 0, 1)
        
        closest = origins + t[:, np.newaxis] * ray_vec
        dist_sq = np.sum((V - closest)**2, axis=1)
        
        return dist_sq < (eye_radius**2)
    
    def trace(self, emitter_pos=None, emitter_power=1.0):
        """
        Main path tracing loop.
        Returns per-surface contributions to screen irradiance and viewer radiance.
        """
        screen_irradiance = {s: 0.0 for s in self.rho.keys() if s != 'screen'}
        viewer_radiance = {s: 0.0 for s in self.rho.keys() if s != 'screen'}
        
        origins = self.generate_screen_samples(self.num_rays)
        directions = self.cosine_weighted_hemisphere(self.screen_normal, self.num_rays)
        
        throughput = np.full(self.num_rays, self.rho['screen'])
        last_surface = np.full(self.num_rays, 'screen', dtype=object)
        
        for depth in range(self.max_depth):
            if len(origins) == 0:
                break
                
            hit_points, hit_normals, surface_names, distances = self.intersect_room(origins, directions)
            viewer_hit = self.check_viewer_intersection(origins, hit_points)
            
            # Accumulate contributions
            for surf_key in screen_irradiance.keys():
                screen_mask = surface_names == 'screen'
                last_mask = last_surface == surf_key
                combined = screen_mask & last_mask
                screen_irradiance[surf_key] += np.sum(throughput[combined])
                
                viewer_mask = viewer_hit & last_mask
                viewer_radiance[surf_key] += np.sum(throughput[viewer_mask])
            
            # Continue non-screen hits
            continue_mask = surface_names != 'screen'
            if not np.any(continue_mask):
                break
            
            cont_origins = hit_points[continue_mask]
            cont_normals = hit_normals[continue_mask]
            cont_surfaces = surface_names[continue_mask]
            cont_throughput = throughput[continue_mask].copy()
            cont_last_surface = last_surface[continue_mask]
            
            # Apply surface reflectance
            for surf in ['wall', 'ceiling', 'floor', 'left', 'right', 'front', 'back']:
                if surf in self.rho:
                    mask = cont_surfaces == surf
                    cont_throughput[mask] *= self.rho[surf]
            
            # Map old surface names to new ones
            for i in range(len(cont_surfaces)):
                if cont_surfaces[i] in self.rho:
                    cont_last_surface[i] = cont_surfaces[i]
            
            # Generate new directions
            new_directions = np.zeros_like(cont_origins)
            for i, normal in enumerate(cont_normals):
                new_directions[i] = self.cosine_weighted_hemisphere(normal, 1)[0]
            
            # Russian roulette termination
            if depth >= 3:
                survival_prob = np.minimum(0.95, cont_throughput)
                survive = np.random.random(len(cont_throughput)) < survival_prob
                cont_throughput[survive] /= np.maximum(survival_prob[survive], 1e-10)
                cont_throughput[~survive] = 0
                
                alive = cont_throughput > 0
                if not np.any(alive):
                    break
                cont_origins = cont_origins[alive]
                new_directions = new_directions[alive]
                cont_throughput = cont_throughput[alive]
                cont_last_surface = cont_last_surface[alive]
            
            origins = cont_origins
            directions = new_directions
            throughput = cont_throughput
            last_surface = cont_last_surface
        
        # Normalize
        for key in screen_irradiance:
            screen_irradiance[key] /= self.num_rays
            viewer_radiance[key] /= self.num_rays
        
        return {
            'screen_irradiance': screen_irradiance,
            'viewer_radiance': viewer_radiance
        }


# ============================================================
# VALIDATION SUITE
# ============================================================
class ValidationSuite:
    def __init__(self):
        self.passed = 0
        self.total = 6
        self.results = []
    
    def assert_test(self, test_name, condition, details=""):
        status = "✅ PASS" if condition else "❌ FAIL"
        if condition:
            self.passed += 1
        self.results.append((test_name, condition, details))
        return condition
    
    def run_all(self):
        # Test 1: Energy conservation
        tracer = PhysicallyAccurateRayTracer(
            room_dims=(2, 2, 2), screen_size=(1, 1),
            reflectances={'screen': 1.0, 'left': 0.5, 'right': 0.5, 
                         'ceiling': 0.5, 'floor': 0.5, 'front': 0.5, 'back': 0.5},
            viewer_pos=(1.5, 1, 1), num_rays=5000, max_depth=8
        )
        results = tracer.trace()
        total_return = sum(results['screen_irradiance'].values())
        self.assert_test("1. Energy conservation (return < 1.0)", 
                        total_return < 1.0, f"Total: {total_return:.4f}")
        
        # Test 2: Zero reflectance = zero contribution
        tracer2 = PhysicallyAccurateRayTracer(
            room_dims=(2, 2, 2), screen_size=(1, 1),
            reflectances={'screen': 1.0, 'left': 0.0, 'right': 0.0, 
                         'ceiling': 0.0, 'floor': 0.0, 'front': 0.0, 'back': 0.0},
            viewer_pos=(1.5, 1, 1), num_rays=3000, max_depth=5
        )
        results2 = tracer2.trace()
        total_return2 = sum(results2['screen_irradiance'].values())
        self.assert_test("2. Zero reflectance = 0 return", 
                        total_return2 < 0.001, f"Total: {total_return2:.6f}")
        
        # Test 3: Symmetric room = symmetric contributions
        tracer3 = PhysicallyAccurateRayTracer(
            room_dims=(3, 3, 3), screen_size=(1.5, 1.5),
            reflectances={'screen': 1.0, 'left': 0.5, 'right': 0.5, 
                         'ceiling': 0.5, 'floor': 0.5, 'front': 0.5, 'back': 0.5},
            viewer_pos=(2.5, 1.5, 1.5), num_rays=10000, max_depth=8
        )
        results3 = tracer3.trace()
        contributions = list(results3['screen_irradiance'].values())
        mean_val = np.mean(contributions)
        max_dev = max(abs(c - mean_val) for c in contributions) / (mean_val + 1e-6)
        self.assert_test("3. Symmetric room = symmetric contributions", 
                        max_dev < 0.3, f"Max deviation: {max_dev*100:.1f}%")
        
        # Test 4: More bounces = more return
        tracer4a = PhysicallyAccurateRayTracer(
            room_dims=(2, 2, 2), screen_size=(1, 1),
            reflectances={'screen': 1.0, 'left': 0.3, 'right': 0.3, 
                         'ceiling': 0.3, 'floor': 0.3, 'front': 0.3, 'back': 0.3},
            viewer_pos=(1.5, 1, 1), num_rays=5000, max_depth=1
        )
        results4a = tracer4a.trace()
        
        tracer4b = PhysicallyAccurateRayTracer(
            room_dims=(2, 2, 2), screen_size=(1, 1),
            reflectances={'screen': 1.0, 'left': 0.3, 'right': 0.3, 
                         'ceiling': 0.3, 'floor': 0.3, 'front': 0.3, 'back': 0.3},
            viewer_pos=(1.5, 1, 1), num_rays=5000, max_depth=10
        )
        results4b = tracer4b.trace()
        
        return_1 = sum(results4a['screen_irradiance'].values())
        return_10 = sum(results4b['screen_irradiance'].values())
        self.assert_test("4. More bounces = more return", 
                        return_10 > return_1, 
                        f"1 bounce: {return_1:.4f}, 10 bounces: {return_10:.4f}")
        
        # Test 5: Higher reflectance = more return
        tracer5a = PhysicallyAccurateRayTracer(
            room_dims=(2, 2, 2), screen_size=(1, 1),
            reflectances={'screen': 1.0, 'left': 0.1, 'right': 0.1, 
                         'ceiling': 0.1, 'floor': 0.1, 'front': 0.1, 'back': 0.1},
            viewer_pos=(1.5, 1, 1), num_rays=5000, max_depth=5
        )
        results5a = tracer5a.trace()
        
        tracer5b = PhysicallyAccurateRayTracer(
            room_dims=(2, 2, 2), screen_size=(1, 1),
            reflectances={'screen': 1.0, 'left': 0.5, 'right': 0.5, 
                         'ceiling': 0.5, 'floor': 0.5, 'front': 0.5, 'back': 0.5},
            viewer_pos=(1.5, 1, 1), num_rays=5000, max_depth=5
        )
        results5b = tracer5b.trace()
        
        return_low = sum(results5a['screen_irradiance'].values())
        return_high = sum(results5b['screen_irradiance'].values())
        self.assert_test("5. Higher reflectance = more return", 
                        return_high > return_low, 
                        f"Low rho: {return_low:.4f}, High rho: {return_high:.4f}")
        
        # Test 6: Per-surface tracking works
        tracer6 = PhysicallyAccurateRayTracer(
            room_dims=(2, 2, 2), screen_size=(1, 1),
            reflectances={'screen': 1.0, 'left': 0.5, 'right': 0.0, 
                         'ceiling': 0.0, 'floor': 0.0, 'front': 0.0, 'back': 0.0},
            viewer_pos=(1.5, 1, 1), num_rays=5000, max_depth=5
        )
        results6 = tracer6.trace()
        left_contrib = results6['screen_irradiance']['left']
        right_contrib = results6['screen_irradiance']['right']
        self.assert_test("6. Per-surface tracking (only left reflects)", 
                        left_contrib > 0.001 and right_contrib < 0.001, 
                        f"Left: {left_contrib:.6f}, Right: {right_contrib:.6f}")
        
        return self.results


# ============================================================
# STREAMLIT APP
# ============================================================
st.set_page_config(page_title="Home Theater Light Tracer", layout="wide")
st.title("🎬 Physically Accurate Home Theater Light Tracer")
st.markdown("Native per-surface tracking with correct rendering equation physics.")

with st.sidebar:
    st.header("⚙️ Room Dimensions (m)")
    L = st.slider("Length", 3.0, 10.0, 4.5, 0.1)
    W = st.slider("Width", 2.0, 8.0, 3.6, 0.1)
    H = st.slider("Height", 2.0, 4.0, 2.7, 0.1)
    
    st.header("📺 Screen Size (m)")
    sw = st.slider("Width", 1.0, 4.0, 2.4, 0.1)
    sh = st.slider("Height", 0.5, 2.5, 1.35, 0.05)
    
    st.header("🎨 Surface Reflectance (0=Black, 1=White)")
    screen_ref = st.slider("Screen", 0.5, 1.0, 1.0, 0.05)
    left_ref = st.slider("Left Wall", 0.0, 0.8, 0.15, 0.01)
    right_ref = st.slider("Right Wall", 0.0, 0.8, 0.15, 0.01)
    ceil_ref = st.slider("Ceiling", 0.0, 0.9, 0.10, 0.01)
    floor_ref = st.slider("Floor", 0.0, 0.5, 0.08, 0.01)
    front_ref = st.slider("Front Wall", 0.0, 0.8, 0.15, 0.01)
    back_ref = st.slider("Back Wall", 0.0, 0.8, 0.20, 0.01)
    
    st.header("👁️ Viewer Position")
    vx = st.slider("Viewer X", 0.0, L, L * 0.75, 0.1)
    vy = st.slider("Viewer Y", 0.0, W, W / 2, 0.1)
    vz = st.slider("Viewer Z", 0.5, H, H * 0.45, 0.1)
    
    st.header("🚀 Simulation")
    rays = st.slider("Ray Count", 1000, 50000, 10000, 1000)
    depth = st.slider("Max Bounces", 1, 15, 10, 1)
    
    run_sim = st.button("🔄 Run Simulation", type="primary", use_container_width=True)
    run_val = st.button("🧪 Run Validation Tests", use_container_width=True)

if run_val:
    with st.spinner("Running physics validation suite..."):
        suite = ValidationSuite()
        results = suite.run_all()
        
        st.subheader(f"Validation Results: {suite.passed}/{suite.total} Passed")
        for test_name, passed, details in results:
            icon = "✅" if passed else "❌"
            st.markdown(f"**{icon} {test_name}**")
            if details:
                st.caption(details)

if run_sim:
    with st.spinner(f"Tracing {rays:,} rays..."):
        tracer = PhysicallyAccurateRayTracer(
            room_dims=(L, W, H),
            screen_size=(sw, sh),
            reflectances={
                'screen': screen_ref,
                'left': left_ref,
                'right': right_ref,
                'ceiling': ceil_ref,
                'floor': floor_ref,
                'front': front_ref,
                'back': back_ref
            },
            viewer_pos=(vx, vy, vz),
            num_rays=rays,
            max_depth=depth
        )
        
        results = tracer.trace()
        st.session_state['results'] = results

if 'results' in st.session_state:
    res = st.session_state['results']
    
    st.success("Simulation Complete!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Screen-Return Irradiance")
        irr = res['screen_irradiance']
        total_irr = sum(irr.values())
        st.metric("Total Return", f"{total_irr*100:.4f}%")
        
        for surface, val in irr.items():
            pct = (val / total_irr * 100) if total_irr > 0 else 0
            st.progress(min(val / 0.1, 1.0))
            st.markdown(f"**{surface.capitalize()}**: {val:.6f} ({pct:.1f}%)")
    
    with col2:
        st.subheader("👁️ Viewer-Directed Radiance")
        rad = res['viewer_radiance']
        total_rad = sum(rad.values())
        st.metric("Total Glare", f"{total_rad*100:.6f}%")
        
        for surface, val in rad.items():
            pct = (val / total_rad * 100) if total_rad > 0 else 0
            st.progress(min(val / 0.01, 1.0))
            st.markdown(f"**{surface.capitalize()}**: {val:.8f} ({pct:.1f}%)")
    
    st.info("""
    **What these numbers mean:**
    - **Screen-Return Irradiance**: Light bouncing off room surfaces and returning to wash out your screen
    - **Viewer-Directed Radiance**: Light bouncing off surfaces directly into your eyes (glare)
    - **Lower is better** for both metrics
    """)
