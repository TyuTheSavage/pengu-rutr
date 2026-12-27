# The driver's operations are a struct before Linux 7.4 and a macro after, so the fdinfo hook goes in here.
s/^\(\t\.postclose = nouveau_drm_postclose,\)\( *\\\)\?$/&\n\t.show_fdinfo = nouveau_show_fdinfo,\2/
s/dma_fence_wait(done_fence, true)/dma_fence_wait(done_fence, false)/
