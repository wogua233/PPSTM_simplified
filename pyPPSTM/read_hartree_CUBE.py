import numpy as np
import matplotlib.pyplot as plt
import os


class HartreeAnalyzer:
    def __init__(self, filepath):
        self.BOHR_TO_ANG = 0.52917721
        self.data, self.meta = self._read_cube(filepath)

        # 矩阵 M 包含三个基矢作为列向量
        matrix = np.column_stack(self.meta['vectors'])
        self.inv_matrix = np.linalg.inv(matrix)

    def _read_cube(self, filepath):
        """解析 Cube 文件并提取元数据"""
        with open(filepath, 'r') as f:
            f.readline();
            f.readline()
            line3 = f.readline().split()
            natoms = int(line3[0])
            origin = np.array([float(x) for x in line3[1:4]])

            line4 = f.readline().split();
            nx = int(line4[0])
            vec1 = np.array([float(x) for x in line4[1:4]])
            line5 = f.readline().split();
            ny = int(line5[0])
            vec2 = np.array([float(x) for x in line5[1:4]])
            line6 = f.readline().split();
            nz = int(line6[0])
            vec3 = np.array([float(x) for x in line6[1:4]])

            for _ in range(abs(natoms)): f.readline()
            if natoms < 0: f.readline()

            data_flat = np.fromiter(f.read().split(), dtype=float)

        expected_points = nx * ny * nz
        data = data_flat[:expected_points].reshape((nx, ny, nz))

        meta = {
            "origin": origin,
            "dims": (nx, ny, nz),
            "vectors": (vec1, vec2, vec3)
        }
        return data, meta

    def get_interpolated_value(self, coord_ang):
        """三线性插值算法"""
        p_bohr = np.array(coord_ang) / self.BOHR_TO_ANG
        idx = np.dot(self.inv_matrix, (p_bohr - self.meta['origin']))

        u, v, w = idx
        nx, ny, nz = self.meta['dims']

        if not (0 <= u < nx - 1 and 0 <= v < ny - 1 and 0 <= w < nz - 1):
            return 0.0

        x0, y0, z0 = int(np.floor(u)), int(np.floor(v)), int(np.floor(w))
        xd, yd, zd = u - x0, v - y0, w - z0

        # 采样 8 个格点点位
        c000 = self.data[x0, y0, z0]
        c100 = self.data[x0 + 1, y0, z0]
        c010 = self.data[x0, y0 + 1, z0]
        c110 = self.data[x0 + 1, y0 + 1, z0]
        c001 = self.data[x0, y0, z0 + 1]
        c101 = self.data[x0 + 1, y0, z0 + 1]
        c011 = self.data[x0, y0 + 1, z0 + 1]
        c111 = self.data[x0 + 1, y0 + 1, z0 + 1]

        # 三维线性混合
        c00 = c000 * (1 - xd) + c100 * xd
        c01 = c001 * (1 - xd) + c101 * xd
        c10 = c010 * (1 - xd) + c110 * xd
        c11 = c011 * (1 - xd) + c111 * xd
        c0 = c00 * (1 - yd) + c10 * yd
        c1 = c01 * (1 - yd) + c11 * yd
        return c0 * (1 - zd) + c1 * zd

    def plot_z_profiles(self, points_info, z_start_ang=None, z_end_ang=None, num_points=300):
        """绘制带起始和终止高度的 Z 剖面图"""
        # 自动计算文件支持的最大物理高度
        origin_z_ang = self.meta['origin'][2] * self.BOHR_TO_ANG
        # Z_max = Origin_Z + (N_z-1) * V3_z
        max_z_ang = (self.meta['origin'][2] + (self.meta['dims'][2] - 1) * self.meta['vectors'][2][
            2]) * self.BOHR_TO_ANG

        # 确定实际绘图的 Z 区间
        start_z = z_start_ang if z_start_ang is not None else origin_z_ang
        end_z = z_end_ang if z_end_ang is not None else max_z_ang

        z_range = np.linspace(start_z, end_z, num_points)

        plt.figure(figsize=(10, 6))

        for p in points_info:
            name = p.get("name", f"({p['coord'][0]}, {p['coord'][1]})")
            x, y = p["coord"]
            potentials = [self.get_interpolated_value((x, y, z)) for z in z_range]
            plt.plot(z_range, potentials, label=name, linewidth=1.8)

        plt.axvline(x=0, color='black', linestyle='--', alpha=0.3)  # 坐标参考线
        plt.xlabel('Z-coordinate ($\AA$)', fontsize=12)
        plt.ylabel('Hartree Potential ($E_h$)', fontsize=12)
        plt.title(f'Z-Profile of Hartree Potential ($Z \in [{start_z:.1f}, {end_z:.1f}]$)', fontsize=13)
        plt.legend(loc='best')
        plt.grid(True, which='both', linestyle=':', alpha=0.5)
        plt.tight_layout()
        plt.show()

    def plot_z_profiles_to_target(self, points_info, target_hartree, z_end_ang, z_start_ang=None, num_points=300):
        """从终止高度向下扫描，绘制到首次精确到达目标 Hartree 势的曲线，并输出积分"""
        origin_z_ang = self.meta['origin'][2] * self.BOHR_TO_ANG
        max_z_ang = (self.meta['origin'][2] + (self.meta['dims'][2] - 1) * self.meta['vectors'][2][
            2]) * self.BOHR_TO_ANG

        if z_end_ang > max_z_ang:
            z_end_ang = max_z_ang
        if z_start_ang is None:
            z_start_ang = origin_z_ang

        # 从终止高度向下生成采样点（z 从高到低）
        z_range = np.linspace(z_end_ang, z_start_ang, num_points)

        plt.figure(figsize=(10, 6))

        # 打印积分结果表头
        print(f"\n{'='*65}")
        print(f"Target Hartree Potential: {target_hartree} Eh | z_end: {z_end_ang} Å")
        print(f"{'Point':<18} {'z_target (Å)':<14} {'Integral (Eh·Å)':<18} {'Normalized (Eh)':<15}")
        print(f"{'-'*65}")

        for p in points_info:
            name = p.get("name", f"({p['coord'][0]}, {p['coord'][1]})")
            x, y = p["coord"]
            potentials = np.array([self.get_interpolated_value((x, y, z)) for z in z_range])

            # 寻找首次穿过 target_hartree 的区间
            cross_idx = None
            for i in range(1, len(potentials)):
                if (potentials[i - 1] - target_hartree) * (potentials[i] - target_hartree) <= 0:
                    cross_idx = i
                    break

            if cross_idx is not None:
                # 在穿过区间内线性插值，得到精确的 z_target
                z_prev, z_curr = z_range[cross_idx - 1], z_range[cross_idx]
                v_prev, v_curr = potentials[cross_idx - 1], potentials[cross_idx]

                if abs(v_curr - v_prev) > 1e-12:
                    t = (target_hartree - v_prev) / (v_curr - v_prev)
                    z_target = z_prev + t * (z_curr - z_prev)
                else:
                    z_target = z_curr

                # 组装曲线：保留穿过点之前的所有离散点，末端接上插值得到的精确点
                z_plot = np.append(z_range[:cross_idx], z_target)
                pot_plot = np.append(potentials[:cross_idx], target_hartree)
            else:
                # 未找到穿过点，退化为最接近的离散点
                cross_idx = np.argmin(np.abs(potentials - target_hartree))
                z_plot = z_range[:cross_idx + 1]
                pot_plot = potentials[:cross_idx + 1]
                print(f"Warning: {name} 在扫描范围内未穿过目标势 {target_hartree} Eh，"
                      f"使用最接近点 (z={z_plot[-1]:.2f} Å, V={pot_plot[-1]:.4f} Eh)")

            # 计算从 z_target（低）到 z_end_ang（高）的积分
            # 反转数组使 z 递增，保证积分方向正确
            integral = np.trapz(pot_plot[::-1], z_plot[::-1])
            length = z_plot[0] - z_plot[-1]  # 终止高度 - 终止坐标 > 0
            normalized = integral / length if length > 0 else 0.0

            print(f"{name:<18} {z_plot[-1]:<14.3f} {integral:<18.6f} {normalized:<15.6f}")

            plt.plot(z_plot, pot_plot, label=name, linewidth=1.8)
            # 精确终止点标记
            plt.scatter([z_plot[-1]], [pot_plot[-1]], s=50, zorder=5)

        print(f"{'='*65}\n")

        plt.axhline(y=target_hartree, color='red', linestyle='--', alpha=0.5,
                    label=f'Target = {target_hartree} $E_h$')
        plt.xlabel('Z-coordinate ($\\AA$)', fontsize=12)
        plt.ylabel('Hartree Potential ($E_h$)', fontsize=12)
        plt.title(f'Z-Profile to Exact {target_hartree} $E_h$ (from Z={z_end_ang:.1f} Å downward)',
                  fontsize=13)
        plt.legend(loc='best')
        plt.grid(True, which='both', linestyle=':', alpha=0.5)
        plt.tight_layout()
        plt.show()

    def get_z_slice(self, z_ang, resolution=None):
        """
        获取给定 z 高度（Å）的 2D Hartree 势切片。
        支持非正交晶胞：在 a-b 平行四边形内均匀采样。
        """
        origin = self.meta['origin']
        vec1, vec2, vec3 = self.meta['vectors']
        nx, ny, nz = self.meta['dims']

        if resolution is None:
            nxs, nys = nx, ny
        else:
            nxs, nys = resolution

        # 在格矢参数空间 (u, v) 中均匀采样，u∈[0, nx-1], v∈[0, ny-1]
        us = np.linspace(0, nx - 1, nxs)
        vs = np.linspace(0, ny - 1, nys)

        slice_data = np.zeros((nys, nxs))
        X = np.zeros((nys, nxs))
        Y = np.zeros((nys, nxs))

        for j, v in enumerate(vs):
            for i, u in enumerate(us):
                # 物理坐标 = origin + u*vec1 + v*vec2（Bohr -> Å）
                r = origin + u * vec1 + v * vec2
                x, y, z_bohr = r
                X[j, i] = x * self.BOHR_TO_ANG
                Y[j, i] = y * self.BOHR_TO_ANG
                slice_data[j, i] = self.get_interpolated_value((X[j, i], Y[j, i], z_ang))

        return X, Y, slice_data

    def plot_z_slice(self, z_ang, resolution=None, cmap='viridis'):
        """
        绘制给定 z 高度（Å）的 2D Hartree 势切片热力图。
        支持非正交晶胞，使用 pcolormesh 正确处理倾斜网格。
        """
        X, Y, slice_data = self.get_z_slice(z_ang, resolution=resolution)

        plt.figure(figsize=(8, 6))
        im = plt.pcolormesh(X, Y, slice_data, shading='gouraud', cmap=cmap)
        cbar = plt.colorbar(im)
        cbar.set_label('Hartree Potential ($E_h$)', fontsize=12)
        plt.xlabel('X ($\\AA$)', fontsize=12)
        plt.ylabel('Y ($\\AA$)', fontsize=12)
        plt.title(f'Hartree Potential Slice at Z = {z_ang:.2f} $\\AA$', fontsize=13)
        plt.axis('equal')
        plt.tight_layout()
        plt.show()

        return X, Y, slice_data
# ================= 使用示例 =================
if __name__ == "__main__":

    # TOAT
    file_path = r"D:\Cauculate\PPSTM-simplified\data\TOAT_Cu111\TOAT_hartree-v_hartree-1_0.cube"
    if os.path.exists(file_path):
        analyzer = HartreeAnalyzer(file_path)
        my_points = [
            {"name": "Site N175", "coord": (11.52,6.54)},
            {"name": "Site O176", "coord": (15.68,6.65)},
            {"name": "Site C163", "coord": (13.56,10.29)},
            {"name": "Site Cu70", "coord": (3.81, 2.23)},
        ]
        # # --- 在此处同时设置起始高度和终止高度 ---
        # analyzer.plot_z_profiles(
        #     my_points,
        #     z_start_ang=10.2,  # 起始高度 (Angstrom)
        #     z_end_ang=17.0  # 终止高度 (Angstrom)
        # )
        # # --- 追踪到目标 Hartree 势 ---
        # analyzer.plot_z_profiles_to_target(
        #     my_points,
        #     target_hartree=-0.175,  # 目标势 (Hartree)
        #     z_end_ang=13.5  # 终止高度（从这儿往下扫描）
        # )
        # --- 绘制给定高度的 2D 切片 ---
        xs, ys, slice_15A = analyzer.plot_z_slice(
            z_ang=15.0,  # 切片高度（Å）
            resolution=None  # None=使用原始分辨率；或设为 (200, 200) 自定义
        )
        # 也可以只取数据不画图：
        # xs, ys, slice_15A = analyzer.get_z_slice(z_ang=15.0)
        # print(slice_15A.shape)  # (ny, nx)

    # # # B-center
    # file_path = r"D:\Cauculate\PPSTM-simplified\data\B_center\B_center_hartree-v_hartree-1_0.cube"
    # if os.path.exists(file_path):
    #     analyzer = HartreeAnalyzer(file_path)
    #     my_points = [
    #         {"name": "Site B178", "coord": (11.54,6.50)},
    #         {"name": "Site O175", "coord": (15.75,6.63)},
    #         {"name": "Site C163", "coord": (13.60,10.29)},
    #     ]
    #     # --- 在此处同时设置起始高度和终止高度 ---
    #     analyzer.plot_z_profiles(
    #         my_points,
    #         z_start_ang=10.0,  # 起始高度 (Angstrom)
    #         z_end_ang=17.0  # 终止高度 (Angstrom)
    #     )

    # # # monomerA
    # file_path = r"D:\Cauculate\PPSTM-simplified\data\monoA_molog-v_hartree-1_0.cube"
    # if os.path.exists(file_path):
    #     analyzer = HartreeAnalyzer(file_path)
    #     my_points = [
    #         {"name": "Site N100", "coord": (8.11,9.09)},
    #         {"name": "Site N101", "coord": (6.81,8.70)},
    #         {"name": "Site N102", "coord": (7.48,11.41)},
    #         {"name": "Site C110", "coord": (12.54,11.49249722)},
    #         {"name": "Site C115", "coord": (7.66,5.09)},
    #     ]
    #     # --- 在此处同时设置起始高度和终止高度 ---
    #     analyzer.plot_z_profiles(
    #         my_points,
    #         z_start_ang=10.0,  # 起始高度 (Angstrom)
    #         z_end_ang=15.5  # 终止高度 (Angstrom)
    #     )
    # #
    # #monomerB
    # file_path = r"D:\Cauculate\PPSTM-simplified\data\monoB_molog-v_hartree-1_0.cube"
    # if os.path.exists(file_path):
    #     analyzer = HartreeAnalyzer(file_path)
    #     my_points = [
    #         {"name": "Site N100", "coord": (8.32,9.19)},
    #         {"name": "Site N101", "coord": (7.03,8.80)},
    #         {"name": "Site N102", "coord": (7.71,11.48)},
    #         {"name": "Site C110", "coord": (12.78,11.55)},
    #         {"name": "Site C114", "coord": (6.87,7.38)},
    #     ]
    #     # --- 在此处同时设置起始高度和终止高度 ---
    #     analyzer.plot_z_profiles(
    #         my_points,
    #         z_start_ang=10.0,  # 起始高度 (Angstrom)
    #         z_end_ang=17.5  # 终止高度 (Angstrom)
    #     )
    #
    # #2mp
    # file_path = r"D:\Cauculate\PPSTM-simplified\data\2mp\higher_cell\2mp_hartree-v_hartree-1_0.cube"
    # if os.path.exists(file_path):
    #     analyzer = HartreeAnalyzer(file_path)
    #     my_points = [
    #         {"name": "Site O", "coord": (9.95,11.50)},
    #         {"name": "Site Fe", "coord": (29.87,11.51)},
    #     ]
    #     # --- 在此处同时设置起始高度和终止高度 ---
    #     analyzer.plot_z_profiles(
    #         my_points,
    #         z_start_ang=11.0,  # 起始高度 (Angstrom)
    #         z_end_ang=20.0  # 终止高度 (Angstrom)
    #     )




    else:
        print("未发现文件。")
