namespace sout_dac_compact {
template<bool Certify,bool Audit>
__device__ __forceinline__ float4 convert_four(float4 packed,
    const sout_prepared_dac_interval::Constants& c,float bu,float res,
    unsigned long long& zeros,unsigned long long& certified,
    unsigned long long& fallback,unsigned long long& uncertain) {
  using namespace sout_prepared_dac_interval;
  const bool active=c.flags&ACTIVE;
  float values[4]={packed.x,packed.y,packed.z,packed.w};
    bool all_zero=(c.flags&ZERO)&&!active;
    if(c.flags&HEALTHY){all_zero=true;
      #pragma unroll
      for(int lane=0;lane<4;++lane)all_zero=all_zero&&fabsf(values[lane])<=c.threshold;
    }
    if(all_zero){
      #pragma unroll
      for(int lane=0;lane<4;++lane){const unsigned sign=(active?__float_as_uint(values[lane]):0u)^__float_as_uint(c.mapping);values[lane]=__uint_as_float(sign&0x80000000u);}
      if constexpr(Audit)zeros+=4;
    }else{
      #pragma unroll
      for(int lane=0;lane<4;++lane){
        float out;
        if constexpr(Certify){
          if(certificate(values[lane],c,res,-bu,bu,out)){values[lane]=out;if constexpr(Audit)++certified;continue;}
          if constexpr(Audit){const float a=fabsf(values[lane]);if((c.flags&CERTIFICATE)&&isfinite(a)&&a>=0x1p-50f&&a<=0x1p30f)++uncertain;}
        }
        values[lane]=native_dac_value(values[lane],c.l2,active,c.mapping,c.nm,res,-bu,bu,0.f);
        if constexpr(Audit)++fallback;
      }
    }

  return make_float4(values[0],values[1],values[2],values[3]);
}
}
