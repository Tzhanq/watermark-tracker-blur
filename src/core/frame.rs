//! 基础类型：矩形、RGB 帧、灰度图与预处理。core 内共用，不依赖外部 crate。

/// 定位坐标用浮点；内部完整坐标不截断（可为负、可超出画面），
/// 截断只发生在实际模糊/绘制时（规格 6）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn center(&self) -> (f32, f32) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }
    /// 外扩边距（模糊框 = 定位框 + padding）。只产生新矩形，不回写定位坐标。
    pub fn expand(&self, pad: f32) -> Rect {
        Rect::new(self.x - pad, self.y - pad, self.w + 2.0 * pad, self.h + 2.0 * pad)
    }
    pub fn translate(&self, dx: f32, dy: f32) -> Rect {
        Rect::new(self.x + dx, self.y + dy, self.w, self.h)
    }
    /// 与画面求交，返回整数像素范围 (x0, y0, x1, y1)，x1/y1 为开区间；无交集返回 None。
    pub fn intersect_frame(&self, frame_w: u32, frame_h: u32) -> Option<(i32, i32, i32, i32)> {
        let x0 = self.x.floor() as i32;
        let y0 = self.y.floor() as i32;
        let x1 = self.right().ceil() as i32;
        let y1 = self.bottom().ceil() as i32;
        let x0 = x0.max(0);
        let y0 = y0.max(0);
        let x1 = x1.min(frame_w as i32);
        let y1 = y1.min(frame_h as i32);
        if x1 <= x0 || y1 <= y0 {
            None
        } else {
            Some((x0, y0, x1, y1))
        }
    }
    pub fn is_valid(&self) -> bool {
        self.w > 0.0 && self.h > 0.0 && self.x.is_finite() && self.y.is_finite()
    }
}

/// RGB24 紧凑帧。
#[derive(Clone)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; (width * height * 3) as usize],
        }
    }
    pub fn byte_len(width: u32, height: u32) -> usize {
        (width * height * 3) as usize
    }
}

/// 浮点灰度图（预处理后可为负值）。
#[derive(Clone)]
pub struct GrayImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl GrayImage {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; (width * height) as usize],
        }
    }
    #[inline]
    pub fn at(&self, x: u32, y: u32) -> f32 {
        self.data[(y * self.width + x) as usize]
    }
    pub fn from_rgb(frame: &RgbFrame) -> GrayImage {
        let mut g = GrayImage::new(frame.width, frame.height);
        for i in 0..(frame.width * frame.height) as usize {
            let r = frame.data[i * 3] as f32;
            let gg = frame.data[i * 3 + 1] as f32;
            let b = frame.data[i * 3 + 2] as f32;
            g.data[i] = 0.299 * r + 0.587 * gg + 0.114 * b;
        }
        g
    }
    /// 高通预处理：像素 − 局部均值。削弱背景慢变化（大面积色块/渐变），
    /// 保留字形笔画边缘；半透明字叠在不同背景上时，剩下的主要是字形结构。
    pub fn highpass(&self, radius: u32) -> GrayImage {
        let blur = self.box_blur(radius);
        let mut out = GrayImage::new(self.width, self.height);
        for i in 0..self.data.len() {
            out.data[i] = self.data[i] - blur.data[i];
        }
        out
    }
    /// 盒式模糊（积分图，边缘收缩窗口）。
    pub fn box_blur(&self, radius: u32) -> GrayImage {
        let (w, h) = (self.width as i32, self.height as i32);
        let integral = IntegralImage::from_gray(self);
        let r = radius as i32;
        let mut out = GrayImage::new(self.width, self.height);
        for y in 0..h {
            let y0 = (y - r).max(0);
            let y1 = (y + r + 1).min(h);
            for x in 0..w {
                let x0 = (x - r).max(0);
                let x1 = (x + r + 1).min(w);
                let sum = integral.rect_sum(x0, y0, x1, y1);
                let n = ((x1 - x0) * (y1 - y0)) as f64;
                out.data[(y * w + x) as usize] = (sum / n) as f32;
            }
        }
        out
    }
    /// 整数倍降采样（块平均），供全画面粗搜。
    pub fn downsample(&self, factor: u32) -> GrayImage {
        if factor <= 1 {
            return self.clone();
        }
        let f = factor as i32;
        let ow = ((self.width as i32 + f - 1) / f) as u32;
        let oh = ((self.height as i32 + f - 1) / f) as u32;
        let mut out = GrayImage::new(ow, oh);
        for oy in 0..oh as i32 {
            for ox in 0..ow as i32 {
                let mut sum = 0.0f32;
                let mut n = 0.0f32;
                for dy in 0..f {
                    for dx in 0..f {
                        let x = ox * f + dx;
                        let y = oy * f + dy;
                        if x < self.width as i32 && y < self.height as i32 {
                            sum += self.at(x as u32, y as u32);
                            n += 1.0;
                        }
                    }
                }
                out.data[(oy as u32 * ow + ox as u32) as usize] = sum / n.max(1.0);
            }
        }
        out
    }
    /// 双线性缩放（模板多尺度搜索用）。
    pub fn resized(&self, new_w: u32, new_h: u32) -> GrayImage {
        if new_w == self.width && new_h == self.height {
            return self.clone();
        }
        let mut out = GrayImage::new(new_w.max(1), new_h.max(1));
        let sx = self.width as f32 / out.width as f32;
        let sy = self.height as f32 / out.height as f32;
        for y in 0..out.height {
            let fy = (y as f32 + 0.5) * sy - 0.5;
            let y0 = fy.floor() as i32;
            let ty = fy - y0 as f32;
            for x in 0..out.width {
                let fx = (x as f32 + 0.5) * sx - 0.5;
                let x0 = fx.floor() as i32;
                let tx = fx - x0 as f32;
                let sample = |xx: i32, yy: i32| -> f32 {
                    let cx = xx.clamp(0, self.width as i32 - 1) as u32;
                    let cy = yy.clamp(0, self.height as i32 - 1) as u32;
                    self.at(cx, cy)
                };
                let v = sample(x0, y0) * (1.0 - tx) * (1.0 - ty)
                    + sample(x0 + 1, y0) * tx * (1.0 - ty)
                    + sample(x0, y0 + 1) * (1.0 - tx) * ty
                    + sample(x0 + 1, y0 + 1) * tx * ty;
                out.data[(y * out.width + x) as usize] = v;
            }
        }
        out
    }
    /// 裁剪子图（整数坐标，自动与画面求交；完全在外返回 None）。
    /// 返回 (子图, 实际左上角 x, 实际左上角 y)。
    pub fn crop(&self, x: i32, y: i32, w: u32, h: u32) -> Option<(GrayImage, i32, i32)> {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w as i32).min(self.width as i32);
        let y1 = (y + h as i32).min(self.height as i32);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let mut out = GrayImage::new((x1 - x0) as u32, (y1 - y0) as u32);
        for yy in y0..y1 {
            for xx in x0..x1 {
                out.data[((yy - y0) as u32 * out.width + (xx - x0) as u32) as usize] =
                    self.at(xx as u32, yy as u32);
            }
        }
        Some((out, x0, y0))
    }
}

/// 积分图（f64 防溢出），窗口求和 O(1)。
pub struct IntegralImage {
    pub width: u32,  // 原图宽
    pub height: u32, // 原图高
    data: Vec<f64>,  // (w+1)*(h+1)
}

impl IntegralImage {
    pub fn from_gray(g: &GrayImage) -> Self {
        Self::build(g, false)
    }
    pub fn from_gray_sq(g: &GrayImage) -> Self {
        Self::build(g, true)
    }
    fn build(g: &GrayImage, squared: bool) -> Self {
        let w = g.width as usize;
        let h = g.height as usize;
        let mut data = vec![0.0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row_sum = 0.0f64;
            for x in 0..w {
                let v = g.data[y * w + x] as f64;
                row_sum += if squared { v * v } else { v };
                data[(y + 1) * (w + 1) + (x + 1)] = data[y * (w + 1) + (x + 1)] + row_sum;
            }
        }
        Self {
            width: g.width,
            height: g.height,
            data,
        }
    }
    /// [x0,x1) × [y0,y1) 求和，坐标自动夹到图内。
    pub fn rect_sum(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> f64 {
        let w = self.width as i32;
        let h = self.height as i32;
        let x0 = x0.clamp(0, w) as usize;
        let x1 = x1.clamp(0, w) as usize;
        let y0 = y0.clamp(0, h) as usize;
        let y1 = y1.clamp(0, h) as usize;
        if x1 <= x0 || y1 <= y0 {
            return 0.0;
        }
        let stride = (self.width + 1) as usize;
        self.data[y1 * stride + x1] - self.data[y0 * stride + x1]
            - self.data[y1 * stride + x0]
            + self.data[y0 * stride + x0]
    }
}
