"""第 2 站：V1 结构化切块器（保留 Markdown 章节路径 + 长表格跨块自动继承表头，等跑通 V0 后亲手实现）。"""
def chunk_mark_down_v1(text:str,max_chars:int=380)->list[str]:
    chunks=[]
    h1=""
    h2=""
    table_header=[]
    body_line=[]
    def flush():
        if not body_line:
            return
        prefix=[]
        if h1 :
            prefix.append(h1)
        if h2 :
            prefix.append(h2)
        if table_header:
            prefix.extend(table_header)
        chunks.append("\n".join(prefix+body_line))
        body_line.clear()
    for raw_line in text.splitlines():
        line=raw_line.strip()
        if not line:
            continue
        if line.startswith("# "):
            flush()
            h1=line
            h2=""
            table_header=[]
        elif line.startswith("## "):
            flush()
            h2=line
            table_header=[]
        elif line.startswith("|"):
            if(len(table_header)<2):
                if(len(table_header)==0):
                    flush()
                table_header.append(line)
            else:
                cur_len=len(h1)+len(h2)+len("\n".join(table_header+body_line))+len(line)
                if body_line and cur_len>max_chars:
                    flush()
                body_line.append(line)
        else:
            if table_header:
                flush()
                table_header=[]
            cur_len=len(h1)+len(h2)+len("\n".join(body_line))+len(line)
            if(cur_len>max_chars):
                flush()
            body_line.append(line)
    flush()
    return chunks