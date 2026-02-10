"""
LLM Prompt 配置面板

这个文件包含了所有 LLM 相关的 prompt 模板。
修改这里的 prompt 后，运行 optimize_mineru_md.py 时会自动使用新的 prompt。
"""

# ============================================================================
# 文本修复 Prompt（用于修复全文文本的 OCR 错误）
# ============================================================================

TEXT_CORRECTION_PROMPT_TEMPLATE = """Fix the OCR errors in this text. The text may have words merged together or incorrectly split, missing spaces, or spelling errors. 
Please restore proper spacing, correct spelling mistakes, and fix any obvious OCR errors while preserving the original meaning and scientific terminology.

Original text: {text}

Corrected text:"""

TEXT_CORRECTION_SYSTEM_PROMPT = "You are a helpful assistant that fixes OCR errors in scientific texts. Return only the corrected text, no explanations."


# ============================================================================
# 图片标题修复 Prompt（用于修复图片标题的 OCR 错误）
# ============================================================================

CAPTION_CORRECTION_PROMPT_TEMPLATE = """Fix the OCR errors in this figure caption. The text may have words merged together or incorrectly split. 
Please restore proper spacing and correct any obvious OCR mistakes while preserving the original meaning and scientific terminology.

Original caption: {caption}

Corrected caption:"""

CAPTION_CORRECTION_SYSTEM_PROMPT = "You are a helpful assistant that fixes OCR errors in scientific figure captions. Return only the corrected text, no explanations."


# ============================================================================
# 表格修复 Prompt（用于修复表格结构和摘要文本位置）
# ============================================================================

TABLE_CORRECTION_PROMPT_TEMPLATE = """You are given a table extracted from a scientific PDF along with the text that follows it.
The table is currently represented using raw HTML or malformed Markdown created by OCR. 
Fix the table so that:
- The table itself has correct Markdown table or HTML structure.
- Descriptive sentences that should appear below the table are moved outside the table.
- Preserve the scientific wording and numbers exactly.
- Do not invent new data.
- Recognize Extended Data Table format (e.g., "Extended Data Table 1 | Simulation outcome summary for reactions 1 and 2a–e") and convert it to proper Markdown table format.
- IMPORTANT: Preserve the Extended Data Table title/header (e.g., "Extended Data Table 1 | ...") as a separate line above the table, NOT inside the table.
- Identify and separate descriptive text that appears inside the table but should be outside (e.g., "Distribution (N=30) of cumulative maximum...").
- Ensure Extended Data Table content is complete and not truncated.

Table block:
{table_block}

Text that follows the table:
{following_text}

Return valid Markdown where the table is well-formed and the descriptive text remains outside the table."""

TABLE_CORRECTION_SYSTEM_PROMPT = "You are a helpful assistant that fixes Markdown tables extracted from scientific PDFs. Return only the corrected Markdown, with the original content preserved."


# ============================================================================
# 文档类型识别 Prompt（用于识别文件夹中的正文和 Supporting Information 文件）
# ============================================================================

DOCUMENT_TYPE_IDENTIFICATION_PROMPT_TEMPLATE = """You are analyzing a folder containing academic paper files. Please identify which file is the main paper and which files are Supporting Information (SI).

Files in the folder:
{file_list}

Please analyze the filenames and respond in JSON format:
{{
  "main": "filename.pdf",
  "si": ["filename1.pdf", "filename2.pdf", ...]
}}

If you cannot determine with certainty, use these heuristics:
- Main paper: usually named "main", "paper", "article", or the paper title
- Supporting Information: usually named "SI", "supplement", "supporting", "supplementary", "appendix", or contains "SI" in the name

Respond ONLY with valid JSON, no explanations."""

DOCUMENT_TYPE_IDENTIFICATION_SYSTEM_PROMPT = "You are a helpful assistant that identifies academic paper files. Return only valid JSON."


# ============================================================================
# Prompt 格式化函数
# ============================================================================

def get_text_correction_prompt(text: str) -> str:
    """
    获取文本修复的 prompt
    
    Args:
        text: 需要修复的文本
    
    Returns:
        格式化后的 prompt
    """
    return TEXT_CORRECTION_PROMPT_TEMPLATE.format(text=text)


def get_caption_correction_prompt(caption: str) -> str:
    """
    获取图片标题修复的 prompt
    
    Args:
        caption: 需要修复的图片标题
    
    Returns:
        格式化后的 prompt
    """
    return CAPTION_CORRECTION_PROMPT_TEMPLATE.format(caption=caption)


def get_table_correction_prompt(table_block: str, following_text: str) -> str:
    """
    获取表格修复的 prompt
    
    Args:
        table_block: 表格原始内容
        following_text: 表格后面的文本内容
    
    Returns:
        格式化后的 prompt
    """
    return TABLE_CORRECTION_PROMPT_TEMPLATE.format(
        table_block=table_block,
        following_text=following_text
    )


def get_document_type_identification_prompt(file_list: str) -> str:
    """
    获取文档类型识别的 prompt
    
    Args:
        file_list: 文件列表字符串（每行一个文件）
    
    Returns:
        格式化后的 prompt
    """
    return DOCUMENT_TYPE_IDENTIFICATION_PROMPT_TEMPLATE.format(file_list=file_list)


# ============================================================================
# SI 内容提取和插入相关 Prompt
# ============================================================================

# SI 图片描述归属判断 Prompt
SI_CAPTION_BELONGING_PROMPT_TEMPLATE = """You are analyzing a Supporting Information (SI) document. Determine if the text below an image belongs to that image's caption.

Image caption: {caption}

Text following the image (next {num_lines} lines):
{following_text}

Please analyze and respond in JSON format:
{{
  "belongs_to_image": true/false,
  "reason": "brief explanation",
  "should_include": true/false
}}

Rules:
- If the text is clearly a continuation or explanation of the image caption, set "belongs_to_image" to true
- If the text is a new section, new figure, or unrelated content, set "belongs_to_image" to false
- If the text contains formulas, tables, or detailed descriptions related to the image, set "should_include" to true
- If the text is just a separator or metadata, set "should_include" to false

Respond ONLY with valid JSON, no explanations."""

SI_CAPTION_BELONGING_SYSTEM_PROMPT = "You are a helpful assistant that analyzes academic documents to determine if text belongs to an image caption. Return only valid JSON."


# SI 引用内容范围判断 Prompt
SI_REFERENCE_CONTENT_RANGE_PROMPT_TEMPLATE = """You are analyzing a main paper document. A reference to Supporting Information (SI) Figure {si_number} was found at line {ref_line}.

Context around the reference (lines {start_line} to {end_line}):
{context}

Please determine:
1. What type of content is being referenced (image only, section, paragraph, formulas, tables, etc.)
2. The complete content range that should be extracted from SI
3. Whether the reference is part of a larger section that should be included

Respond in JSON format:
{{
  "content_type": "image" | "section" | "paragraph" | "formulas" | "tables" | "mixed",
  "should_extract_section": true/false,
  "should_extract_paragraphs": true/false,
  "should_extract_formulas": true/false,
  "should_extract_tables": true/false,
  "extraction_scope": "brief description of what should be extracted",
  "reason": "brief explanation"
}}

Rules:
- If the reference mentions "Section", "subsection", or section numbers, set "should_extract_section" to true
- If the reference is in a paragraph discussing the SI content, set "should_extract_paragraphs" to true
- If formulas or equations are mentioned, set "should_extract_formulas" to true
- If tables are mentioned, set "should_extract_tables" to true
- Consider the context: if it's a brief mention, extract only the image; if it's a detailed discussion, extract more content

Respond ONLY with valid JSON, no explanations."""

SI_REFERENCE_CONTENT_RANGE_SYSTEM_PROMPT = "You are a helpful assistant that analyzes academic paper references to determine what content should be extracted from Supporting Information. Return only valid JSON."


# SI 插入位置判断 Prompt
SI_INSERTION_POSITION_PROMPT_TEMPLATE = """You are merging Supporting Information content into a main paper. An SI reference was found at line {ref_line}.

Context around the reference:
- Line {ref_line}: {ref_line_content}
- Next {num_lines} lines after the reference:
{following_lines}

Please determine the best insertion position for the SI content to avoid breaking formulas, tables, or other structured content.

Respond in JSON format:
{{
  "insert_immediately": true/false,
  "insert_after_formula": true/false,
  "insert_after_table": true/false,
  "insert_after_section": true/false,
  "insert_at_line": {line_number},
  "reason": "brief explanation"
}}

Rules:
- If the next line(s) contain a formula (starting with $$ or containing LaTeX), set "insert_after_formula" to true and do NOT insert immediately
- If the next line(s) contain a table (starting with | or containing table structure), set "insert_after_table" to true and do NOT insert immediately
- If the next line(s) are part of a section header or structured content, set "insert_after_section" to true
- Only set "insert_immediately" to true if the following content is plain text or paragraphs
- Specify the exact line number where insertion should occur in "insert_at_line"

Respond ONLY with valid JSON, no explanations."""

SI_INSERTION_POSITION_SYSTEM_PROMPT = "You are a helpful assistant that determines optimal insertion positions for content in academic documents. Return only valid JSON."


# ============================================================================
# 数学公式修复 Prompt（用于修复块级公式的换行问题）
# ============================================================================

MATH_LINE_BREAK_FIX_PROMPT_TEMPLATE = """Fix the LaTeX math formula below. The formula may have incorrect line breaks that cause KaTeX parse errors.

Common issues:
- Block-level formulas contain `\(` or `\)` inside `$$...$$` delimiters (this causes "Can't use function '\(' in math mode" error)
- Block-level formulas split across lines incorrectly
- Inline math delimiters `\(` and `\)` used incorrectly in block math context
- Formulas that should be block-level (using `$$...$$`) but are formatted as inline

Original formula block:
{math_block}

Context (surrounding lines):
{context}

Please fix the formula so that:
- Block-level formulas use `$$...$$` delimiters ONLY
- Remove ALL `\(` and `\)` from inside `$$...$$` block math (these cause KaTeX parse errors)
- Block-level formulas can be on single lines or properly formatted multi-line blocks
- Inline formulas use `\(...\)` or `$...$` delimiters (but NOT inside `$$...$$`)
- The formula is valid LaTeX that can be parsed by KaTeX without errors

IMPORTANT: If you see `\(` or `\)` inside a `$$...$$` block, remove them completely. For example:
- WRONG: `$$\(sigma^{{2}}(\mathbf{{x}}) = ...\)$$`
- CORRECT: `$$sigma^{{2}}(\mathbf{{x}}) = ...$$`

Return only the corrected formula block, preserving the original mathematical content."""

MATH_LINE_BREAK_FIX_SYSTEM_PROMPT = "You are a helpful assistant that fixes LaTeX math formulas in scientific documents. Return only the corrected formula, no explanations."


# ============================================================================
# 图片引用修复 Prompt（用于修复图片引用中的换行问题）
# ============================================================================

FIGURE_REFERENCE_FIX_PROMPT_TEMPLATE = """Fix the figure reference below. The reference may have incorrect line breaks between "Fig." or "Figure" and the number.

Common issues:
- "Fig.\n1a" should be "Fig. 1a" (line break between "Fig." and number)
- "Fig.\n4d" should be "Fig. 4d" (line break in the same line)
- "(Fig.\n1a)." should be "(Fig. 1a)."
- "Figure\nS1" should be "Figure S1"

Original text with figure reference:
{text}

Context (surrounding lines):
{context}

Please fix the figure reference so that:
- "Fig." or "Figure" is directly followed by a space and the number (NO line breaks, NO newlines)
- Remove ALL newline characters (`\n`) between "Fig."/ "Figure" and the number
- References in parentheses like "(Fig. 1a)" are kept together
- The reference format is preserved (e.g., "Fig. 1a", "Figure S1", "(Fig. 4c)")

IMPORTANT: The output should be a single line with no line breaks between "Fig."/ "Figure" and the number.

Return only the corrected text with the figure reference fixed."""

FIGURE_REFERENCE_FIX_SYSTEM_PROMPT = "You are a helpful assistant that fixes figure references in scientific documents. Return only the corrected text, no explanations."


# Prompt 格式化函数
def get_si_caption_belonging_prompt(caption: str, following_text: str, num_lines: int = 10) -> str:
    """
    获取 SI 图片描述归属判断的 prompt
    
    Args:
        caption: 图片标题
        following_text: 图片下方的文本
        num_lines: 检查的行数
    
    Returns:
        格式化后的 prompt
    """
    return SI_CAPTION_BELONGING_PROMPT_TEMPLATE.format(
        caption=caption,
        following_text=following_text,
        num_lines=num_lines
    )


def get_si_reference_content_range_prompt(
    si_number: str,
    ref_line: int,
    context: str,
    start_line: int,
    end_line: int
) -> str:
    """
    获取 SI 引用内容范围判断的 prompt
    
    Args:
        si_number: SI 编号（如 "S1"）
        ref_line: 引用所在行号
        context: 引用周围的上下文
        start_line: 上下文起始行号
        end_line: 上下文结束行号
    
    Returns:
        格式化后的 prompt
    """
    return SI_REFERENCE_CONTENT_RANGE_PROMPT_TEMPLATE.format(
        si_number=si_number,
        ref_line=ref_line,
        context=context,
        start_line=start_line,
        end_line=end_line
    )


def get_si_insertion_position_prompt(
    ref_line: int,
    ref_line_content: str,
    following_lines: str,
    num_lines: int = 5
) -> str:
    """
    获取 SI 插入位置判断的 prompt
    
    Args:
        ref_line: 引用所在行号
        ref_line_content: 引用行的内容
        following_lines: 引用后的几行内容
        num_lines: 检查的行数
    
    Returns:
        格式化后的 prompt
    """
    return SI_INSERTION_POSITION_PROMPT_TEMPLATE.format(
        ref_line=ref_line,
        ref_line_content=ref_line_content,
        following_lines=following_lines,
        num_lines=num_lines,
        line_number=ref_line + 1
    )


def get_math_line_break_fix_prompt(math_block: str, context: str = "") -> str:
    """
    获取数学公式换行修复的 prompt
    
    Args:
        math_block: 需要修复的公式块
        context: 公式周围的上下文
    
    Returns:
        格式化后的 prompt
    """
    return MATH_LINE_BREAK_FIX_PROMPT_TEMPLATE.format(
        math_block=math_block,
        context=context
    )


def get_figure_reference_fix_prompt(text: str, context: str = "") -> str:
    """
    获取图片引用修复的 prompt
    
    Args:
        text: 包含图片引用的文本
        context: 文本周围的上下文
    
    Returns:
        格式化后的 prompt
    """
    return FIGURE_REFERENCE_FIX_PROMPT_TEMPLATE.format(
        text=text,
        context=context
    )

