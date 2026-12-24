
"""Pure Python Parquet (flat, snappy, RLE/dictionary, V1 pages) fallback reader.
Scope-limited for Spark-generated UWF ZeekData24 files.
This is an independent backup when pyarrow/fastparquet are unavailable.
"""
import ctypes, struct, numpy as np
from thrift.protocol import TCompactProtocol
from thrift.transport import TTransport
from thrift.Thrift import TType
from pathlib import Path

_snappy=ctypes.CDLL('libsnappy.so.1')
_snappy.snappy_uncompressed_length.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t)]
_snappy.snappy_uncompressed_length.restype=ctypes.c_int
_snappy.snappy_uncompress.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)]
_snappy.snappy_uncompress.restype=ctypes.c_int

def unsnappy(x):
    ln=ctypes.c_size_t()
    assert _snappy.snappy_uncompressed_length(x,len(x),ctypes.byref(ln))==0
    out=ctypes.create_string_buffer(ln.value)
    assert _snappy.snappy_uncompress(x,len(x),out,ctypes.byref(ln))==0
    return out.raw[:ln.value]

def val(p,t):
    if t==TType.STRUCT:
        r={}
        p.readStructBegin()
        while True:
            name,tp,num=p.readFieldBegin()
            if tp==TType.STOP:break
            r[num]=val(p,tp);p.readFieldEnd()
        p.readStructEnd()
        return r
    if t==TType.LIST:
        tp,n=p.readListBegin()
        r=[val(p,tp) for _ in range(n)]
        p.readListEnd()
        return r
    if t==TType.MAP:
        k,v,n=p.readMapBegin();r={val(p,k):val(p,v) for _ in range(n)};p.readMapEnd();return r
    if t==TType.BOOL:return p.readBool()
    if t==TType.BYTE:return p.readByte()
    if t==TType.I16:return p.readI16()
    if t==TType.I32:return p.readI32()
    if t==TType.I64:return p.readI64()
    if t==TType.DOUBLE:return p.readDouble()
    if t==TType.STRING:return p.readBinary()
    raise ValueError(t)
def thrift_read(f):
    return val(TCompactProtocol.TCompactProtocol(TTransport.TFileObjectTransport(f)),TType.STRUCT)

def metadata(path):
    with open(path,'rb') as f:
        assert f.read(4)==b'PAR1'
        f.seek(-8,2); sz,magic=struct.unpack('<I4s',f.read(8));assert magic==b'PAR1'
        f.seek(-8-sz,2)
        m=thrift_read(f)
        return m

def uleb(buf,pos):
    v=0; shift=0
    while True:
        b=buf[pos];pos+=1;v|=(b&0x7f)<<shift
        if b<128:return v,pos
        shift+=7

def hybrid(buf,bit_width,n):
    if bit_width==0:return np.zeros(n,dtype=np.int32)
    out=np.empty(n,dtype=np.int32);pos=0; j=0
    length_value=(bit_width+7)//8
    weights=1<<np.arange(bit_width,dtype=np.int64)
    while j<n:
        hdr,pos=uleb(buf,pos); cnt=hdr>>1
        if hdr&1:
            n_vals=cnt*8
            byte_count=cnt*bit_width
            raw=np.frombuffer(buf,dtype=np.uint8,count=byte_count,offset=pos)
            vals=np.unpackbits(raw,bitorder='little').reshape(n_vals,bit_width)@weights
            take=min(n-j,n_vals)
            out[j:j+take]=vals[:take];j+=take;pos+=byte_count
        else:
            vv=int.from_bytes(buf[pos:pos+length_value],"little")
            pos+=length_value
            take=min(n-j,cnt)
            if take<=0:raise RuntimeError("Invalid RLE run")
            out[j:j+take]=vv;j+=take
    return out

def decode_plain(buf,typ,n):
    if typ==6:  # BYTE_ARRAY
        v=[];offset=0
        for _ in range(n):
            sz=struct.unpack_from('<I',buf,offset)[0];offset+=4
            v.append(buf[offset:offset+sz].decode('utf-8',errors='replace'));offset+=sz
        return v
    if typ==0:
        return np.unpackbits(np.frombuffer(buf,dtype=np.uint8),bitorder='little')[:n].astype(bool)
    if typ==1:return np.frombuffer(buf,dtype='<i4',count=n).copy()
    if typ==2:return np.frombuffer(buf,dtype='<i8',count=n).copy()
    if typ==4:return np.frombuffer(buf,dtype='<f4',count=n).copy()
    if typ==5:return np.frombuffer(buf,dtype='<f8',count=n).copy()
    raise ValueError(('Unsupported type',typ,n))

def read_column(path,col,met=None):
    met=metadata(path) if met is None else met
    group=met[4][0]
    d={x[3][3][0].decode():x[3] for x in group[1]}
    m=d[col]
    t=m[1]
    start=m.get(11,m[9])
    dictionary=None;result=[]
    with open(path,'rb') as f:
        f.seek(start)
        while len(result)<m[5]:
            h=thrift_read(f)
            chunk=f.read(h[3])
            # page V1 and dictionary: all compressed using snappy; V2 levels uncompressed
            if h[1]==2:
                raw=unsnappy(chunk) if m[4]==1 else chunk
                dictionary=decode_plain(raw,t,h[7][1])
                continue
            if h[1]==0:
                hd=h[5]
                n=hd[1]; enc=hd[2]
                raw=unsnappy(chunk) if m[4]==1 else chunk
                if len(raw)!=h[2]:raise ValueError(('Uncompressed size mismatch',col,len(raw),h[2]))
                present=None
                if col!='label_binary': # nullable optional, check schema
                    size=struct.unpack_from('<I',raw,0)[0]
                    present=hybrid(raw[4:4+size],1,n).astype(bool)
                    raw=raw[4+size:]
                n_nonnull=n if present is None else int(present.sum())
                if enc in (2,8):
                    assert dictionary is not None, (col,'no dictionary')
                    bw=raw[0];ind=hybrid(raw[1:],bw,n_nonnull)
                    values=[dictionary[i] for i in ind]
                elif enc==0:
                    values=decode_plain(raw,t,n_nonnull)
                else:
                    raise ValueError((col,'unexpected encoding',enc))
                if present is None or present.all():result.extend(values)
                else:
                    values=iter(values)
                    result.extend(next(values) if x else None for x in present)
            elif h[1]==3:
                raise ValueError((col,'V2 page unsupported',h))
            else:raise ValueError((col,'Other page type',h))
    if len(result)!=m[5]:raise RuntimeError((col,len(result),m[5]))
    return result

def load_columns(path,columns):
    import pandas as pd
    m=metadata(path)
    return pd.DataFrame({c:read_column(path,c,m) for c in columns})
