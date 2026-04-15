# Slidev 注意事项

## LaTeX 公式渲染

在 Slidev 中，`$...$` LaTeX 公式写在 HTML 单行内联标签内（如 `<b>`, `<span>`, `<div>` 的单行写法）时**不会被渲染**。

**错误写法：**
```html
<div class="...">
  <b>标题</b><br>
  公式 $R_{\text{Hit}}$ 在这里
</div>
```

**正确写法：** 改为 Markdown 块级写法，内容前后加空行：
```html
<div class="...">

**标题**

公式 $R_{\text{Hit}}$ 在这里

</div>
```

规则：只要 `$...$` 公式所在行前后有空行（Markdown 块级），解析器就能正确渲染 LaTeX。
