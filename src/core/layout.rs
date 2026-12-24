//! 字格模型：完整框拆字格、单字反推整串框（规格 2/3）。
//! 一套公式覆盖首字/中间字/末字，不分叉打补丁。
//! 注：半字遮挡部分匹配按用户 2026-12-24 决定暂缓，第一版不实现；
//! 字格模型本身保持可扩展（将来子区域反推可在此基础上加）。

use super::frame::Rect;

/// 固定文字水印的排版模型：横排、等宽字格（字间距包含在字格内）。
#[derive(Clone, Debug)]
pub struct WatermarkLayout {
    pub text: String,
    pub chars: Vec<char>,
    /// 初始框选时的字格大小（scale=1 基准）。
    pub cell_w: f32,
    pub cell_h: f32,
    pub initial_box: Rect,
}

impl WatermarkLayout {
    pub fn from_full_box(text: &str, full_box: Rect) -> Result<Self, String> {
        let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
        if chars.is_empty() {
            return Err("水印文字不能为空".to_string());
        }
        if !full_box.is_valid() || full_box.w < chars.len() as f32 * 4.0 || full_box.h < 4.0 {
            return Err("框选区域太小，请框住完整水印文字".to_string());
        }
        let cell_w = full_box.w / chars.len() as f32;
        Ok(Self {
            text: chars.iter().collect(),
            chars,
            cell_w,
            cell_h: full_box.h,
            initial_box: full_box,
        })
    }

    pub fn char_count(&self) -> usize {
        self.chars.len()
    }
    pub fn full_w(&self, scale: f32) -> f32 {
        self.cell_w * self.chars.len() as f32 * scale
    }
    pub fn full_h(&self, scale: f32) -> f32 {
        self.cell_h * scale
    }

    /// 整串框 → 第 index 个字的字格。
    pub fn char_cell_rect(&self, full_box: Rect, index: usize) -> Rect {
        let scale = full_box.h / self.cell_h;
        Rect::new(
            full_box.x + index as f32 * self.cell_w * scale,
            full_box.y,
            self.cell_w * scale,
            self.cell_h * scale,
        )
    }

    /// 字格 → 整串框（单字反推，规格 3）。
    /// scale 由字格大小与基准字格大小之比得出，整串等比例缩放。
    pub fn infer_full_box_from_cell(&self, index: usize, cell: Rect) -> Rect {
        let scale = cell.h / self.cell_h;
        Rect::new(
            cell.x - index as f32 * self.cell_w * scale,
            cell.y,
            self.full_w(scale),
            self.full_h(scale),
        )
    }

    /// 是否有重复字（单字序号可能分不清，规格 7）。
    pub fn has_duplicate_chars(&self) -> bool {
        let mut seen = std::collections::HashSet::new();
        self.chars.iter().any(|c| !seen.insert(*c))
    }
    /// 与 index 处字形相同的其他序号。
    pub fn same_char_indices(&self, index: usize) -> Vec<usize> {
        self.chars
            .iter()
            .enumerate()
            .filter(|(i, c)| *i != index && **c == self.chars[index])
            .map(|(i, _)| i)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> WatermarkLayout {
        // 三字名，每字格 40x40，整串 120x40，初始框 (100,50)
        WatermarkLayout::from_full_box("狂炫哥", Rect::new(100.0, 50.0, 120.0, 40.0)).unwrap()
    }

    #[test]
    fn split_cells() {
        let l = layout();
        assert_eq!(l.char_count(), 3);
        assert_eq!(l.char_cell_rect(l.initial_box, 0), Rect::new(100.0, 50.0, 40.0, 40.0));
        assert_eq!(l.char_cell_rect(l.initial_box, 2), Rect::new(180.0, 50.0, 40.0, 40.0));
    }

    #[test]
    fn infer_from_first_middle_last() {
        let l = layout();
        // 只认到首字在 (500,200)：向右补
        assert_eq!(
            l.infer_full_box_from_cell(0, Rect::new(500.0, 200.0, 40.0, 40.0)),
            Rect::new(500.0, 200.0, 120.0, 40.0)
        );
        // 只认到中间字在 (540,200)：两边补
        assert_eq!(
            l.infer_full_box_from_cell(1, Rect::new(540.0, 200.0, 40.0, 40.0)),
            Rect::new(500.0, 200.0, 120.0, 40.0)
        );
        // 只认到末字在 (580,200)：向左补
        assert_eq!(
            l.infer_full_box_from_cell(2, Rect::new(580.0, 200.0, 40.0, 40.0)),
            Rect::new(500.0, 200.0, 120.0, 40.0)
        );
    }

    #[test]
    fn infer_scaled() {
        let l = layout();
        // 中间字放大 1.5 倍：字格 60x60，整串 180x60
        let full = l.infer_full_box_from_cell(1, Rect::new(560.0, 200.0, 60.0, 60.0));
        assert_eq!(full, Rect::new(500.0, 200.0, 180.0, 60.0));
        // 缩小 0.5 倍
        let full = l.infer_full_box_from_cell(2, Rect::new(540.0, 200.0, 20.0, 20.0));
        assert_eq!(full, Rect::new(500.0, 200.0, 60.0, 20.0));
    }

    #[test]
    fn infer_beyond_frame_edge_keeps_coordinates() {
        let l = layout();
        // 末字在画面右边缘外侧附近，整串框部分超出画面：内部坐标不截断
        let full = l.infer_full_box_from_cell(2, Rect::new(1260.0, 680.0, 40.0, 40.0));
        assert_eq!(full, Rect::new(1180.0, 680.0, 120.0, 40.0));
        assert!(full.right() > 1280.0);
        // 模糊交集只取画面内
        assert_eq!(full.intersect_frame(1280, 720), Some((1180, 680, 1280, 720)));
        // 完全在画面外
        assert_eq!(Rect::new(-200.0, 0.0, 100.0, 40.0).intersect_frame(1280, 720), None);
    }

    #[test]
    fn roundtrip_cell() {
        let l = layout();
        let full = Rect::new(333.0, 222.0, 180.0, 60.0); // scale 1.5
        for i in 0..3 {
            let cell = l.char_cell_rect(full, i);
            assert_eq!(l.infer_full_box_from_cell(i, cell), full);
        }
    }

    #[test]
    fn padding_does_not_feed_back() {
        // 定位框外扩得到模糊框，定位框本身不变；反复外扩不累积到定位上
        let loc = Rect::new(500.0, 200.0, 120.0, 40.0);
        let blur = loc.expand(6.0);
        assert_eq!(blur, Rect::new(494.0, 194.0, 132.0, 52.0));
        assert_eq!(loc, Rect::new(500.0, 200.0, 120.0, 40.0));
    }

    #[test]
    fn duplicate_chars() {
        let l = WatermarkLayout::from_full_box("炫炫", Rect::new(0.0, 0.0, 80.0, 40.0)).unwrap();
        assert!(l.has_duplicate_chars());
        assert_eq!(l.same_char_indices(0), vec![1]);
        assert!(!layout().has_duplicate_chars());
    }

    #[test]
    fn invalid_input() {
        assert!(WatermarkLayout::from_full_box("", Rect::new(0.0, 0.0, 80.0, 40.0)).is_err());
        assert!(WatermarkLayout::from_full_box("狂炫", Rect::new(0.0, 0.0, 4.0, 4.0)).is_err());
    }
}
