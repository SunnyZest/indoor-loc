"""用 DEPLOY_TWO_LAPTOPS.md 重新生成《两台笔记本部署操作手册.docx》。

复用原文档的 styles.xml / numbering.xml / settings.xml，
只重建 document.xml，输出结构干净的 Word（标题层级、表格、编号列表都正常）。

    D:\\miniconda3\\envs\\yolov8\\python.exe -X utf8 tools\\md_to_manual_docx.py
"""
import io
import os
import re
import shutil
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(ROOT, "DEPLOY_TWO_LAPTOPS.md")
DOCX = os.path.join(ROOT, "两台笔记本部署操作手册.docx")
TEMPLATE = os.path.join(ROOT, "两台笔记本部署操作手册.bak.docx")

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _run(content, bold=False, code=False):
    if code:
        rpr = ('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" '
               'w:eastAsia="Consolas" w:cs="Consolas"/>')
    else:
        rpr = '<w:rFonts w:hint="eastAsia"/>'
    if bold:
        rpr += '<w:b w:val="1"/>'
    return ('<w:r><w:rPr>%s</w:rPr><w:t xml:space="preserve">%s</w:t></w:r>'
            % (rpr, esc(content)))


def runs(text, bold=False, mono=False):
    """支持 `code` 和 **加粗** 两种行内标记。"""
    out = []
    for seg in re.split(r"(`[^`]+`)", text):
        if not seg:
            continue
        if seg.startswith("`") and seg.endswith("`") and len(seg) > 1:
            out.append(_run(seg[1:-1], bold=bold, code=True))
            continue
        for piece in re.split(r"(\*\*[^*]+\*\*)", seg):
            if not piece:
                continue
            if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
                out.append(_run(piece[2:-2], bold=True, code=mono))
            else:
                out.append(_run(piece, bold=bold, code=mono))
    return "".join(out)


def p(text, bold=False):
    return "<w:p>%s</w:p>" % runs(text, bold=bold)


def code_block(text):
    out = []
    for line in text.split("\n"):
        out.append('<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F5F5F5"/>'
                   '<w:spacing w:before="0" w:after="0"/></w:pPr>'
                   '<w:r><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" '
                   'w:eastAsia="Consolas" w:cs="Consolas"/><w:sz w:val="18"/></w:rPr>'
                   '<w:t xml:space="preserve">%s</w:t></w:r></w:p>'
                   % esc(line if line else " "))
    return "".join(out)


def heading(level, text):
    if level == 1:
        style, outline, size = "000002", 0, 44
    elif level == 2:
        style, outline, size = "000003", 1, 32
    else:
        style, outline, size = "000004", 2, 32
    return ('<w:p><w:pPr><w:pStyle w:val="%s"/><w:keepNext w:val="1"/>'
            '<w:keepLines w:val="1"/><w:spacing w:before="100" '
            'w:beforeAutospacing="1" w:after="100" w:afterAutospacing="1"/>'
            '<w:outlineLvl w:val="%d"/><w:rPr><w:sz w:val="%d"/>'
            '<w:szCs w:val="%d"/></w:rPr></w:pPr>'
            '<w:r><w:rPr><w:rFonts w:hint="eastAsia"/><w:b w:val="1"/>'
            '<w:sz w:val="%d"/></w:rPr><w:t>%s</w:t></w:r></w:p>'
            % (style, outline, size, size, size, esc(text)))


def bullet(text, num_id=1):
    return ('<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="%d"/>'
            '</w:numPr></w:pPr>%s</w:p>' % (num_id, runs(text)))


def cell(text, bold=False, width=2768):
    return ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/><w:tcMar/>'
            '<w:vAlign w:val="center"/></w:tcPr><w:p>%s</w:p></w:tc>'
            % (width, runs(text, bold=bold)))


def table(header, rows):
    border = "".join('<w:%s w:val="single" w:color="CBCDD1" w:sz="6" w:space="0"/>' % s
                     for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    ncols = len(header)
    width = 8304 // ncols
    out = ['<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>%s'
           '</w:tblBorders><w:tblLayout w:type="autofit"/><w:tblCellMar>'
           '<w:top w:w="15" w:type="dxa"/><w:left w:w="15" w:type="dxa"/>'
           '<w:bottom w:w="15" w:type="dxa"/><w:right w:w="15" w:type="dxa"/>'
           '</w:tblCellMar></w:tblPr><w:tblGrid>%s</w:tblGrid>'
           % (border, ('<w:gridCol w:w="%d"/>' % width) * ncols)]
    out.append('<w:tr><w:trPr><w:tblHeader w:val="1"/></w:trPr>')
    out.append("".join(cell(h, bold=True, width=width) for h in header))
    out.append("</w:tr>")
    for r in rows:
        out.append("<w:tr>" + "".join(cell(c, width=width) for c in r) + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def split_row(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells


def convert(md_text):
    lines = md_text.split("\n")
    body = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 代码块
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            body.append(code_block("\n".join(buf)))
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            body.append(heading(min(level, 3), m.group(2).strip()))
            i += 1
            continue

        # 表格
        if stripped.startswith("|") and i + 1 < len(lines) and \
                re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            header = split_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            body.append(table(header, rows))
            continue

        # 引用
        if stripped.startswith(">"):
            body.append(p(stripped.lstrip("> ").strip()))
            i += 1
            continue

        # 列表
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            item = [m.group(2)]
            i += 1
            # 续行（缩进的同一项）
            while i < len(lines):
                nxt = lines[i]
                if not nxt.strip():
                    break
                if nxt[:1] in (" ", "\t") and not re.match(r"^\s*[-*]\s+", nxt) \
                        and not re.match(r"^\s*\d+\.\s+", nxt):
                    item.append(nxt.strip())
                    i += 1
                    continue
                break
            body.append(bullet("".join(item), num_id=2))
            continue
        if re.match(r"^[-*]\s+", stripped):
            body.append(bullet(re.sub(r"^[-*]\s+", "", stripped), num_id=1))
            i += 1
            continue

        # 普通段落（合并连续行）
        buf = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith("```")
                    or nxt.startswith("|") or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^\d+\.\s+", nxt)):
                break
            buf.append(nxt)
            i += 1
        body.append(p("".join(buf)))

    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<w:document xmlns:w="%s" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<w:body>%s'
            '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
            'w:header="851" w:footer="992" w:gutter="0"/></w:sectPr>'
            '</w:body></w:document>' % (W_NS, "".join(body)))


def main():
    md = io.open(MD, encoding="utf-8").read()
    xml = convert(md)

    with zipfile.ZipFile(TEMPLATE) as z:
        keep = [(info, z.read(info.filename)) for info in z.infolist()
                if info.filename != "word/document.xml"]

    tmp = tempfile.mktemp(suffix=".docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in keep:
            z.writestr(info, data)
        z.writestr("word/document.xml", xml.encode("utf-8"))
    shutil.move(tmp, DOCX)

    print("generated:", DOCX)
    print("document.xml length:", len(xml))


if __name__ == "__main__":
    main()
