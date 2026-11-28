"""Offline research only: tensor order and integrity fields remain unverified."""
import struct
def replace_bank(template, expected, replacement):
    marker=b"G3C2BANK"
    p=template.find(marker)
    if p<0 or template.find(marker,p+1)>=0: raise ValueError("Expected unique bank")
    if p+64>len(template): raise ValueError("Truncated header")
    if struct.unpack_from("<4I",template,p+8)!=(3,1,1871,44100): raise ValueError("Unsupported bank")
    if template[p+24:p+28]!=b"NT32": raise ValueError("Unsupported tag")
    start=p+64
    end=start+7484
    if len(expected)!=7484 or len(replacement)!=7484 or template[start:end]!=expected: raise ValueError("Bank mismatch")
    result=template[:start]+replacement+template[end:]
    assert len(result)==len(template)
    return result
