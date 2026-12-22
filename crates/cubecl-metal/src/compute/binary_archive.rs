//! Best-effort binary archives for a single compute pipeline. The bytes are
//! stored by the compilation store; Metal's file-based API only sees private
//! temporary files, so simultaneous processes never mutate the same archive.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLPipelineOption,
};
use std::path::Path;

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

fn file_url(path: &Path) -> Option<Retained<NSURL>> {
    Some(NSURL::fileURLWithPath(&NSString::from_str(path.to_str()?)))
}

fn pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    descriptor: &MTLComputePipelineDescriptor,
    archive: &Retained<ProtocolObject<dyn MTLBinaryArchive>>,
) -> Option<Pipeline> {
    let archives = NSArray::from_retained_slice(&[archive.clone()]);
    descriptor.setBinaryArchives(Some(&archives));
    let result = device.newComputePipelineStateWithDescriptor_options_reflection_error(
        descriptor,
        MTLPipelineOption::FailOnBinaryArchiveMiss,
        None,
    );
    // The ordinary compiler must remain available even if the archive is
    // incompatible with the installed driver or misses this pipeline.
    descriptor.setBinaryArchives(None);
    result
        .map_err(|err| log::debug!("Metal binary archive miss: {err:?}"))
        .ok()
}

pub(super) fn load(
    device: &ProtocolObject<dyn MTLDevice>,
    descriptor: &MTLComputePipelineDescriptor,
    bytes: &[u8],
) -> Option<Pipeline> {
    let temporary = tempfile::tempdir().ok()?;
    let path = temporary.path().join("pipeline.metallib");
    std::fs::write(&path, bytes).ok()?;
    let config = MTLBinaryArchiveDescriptor::new();
    let url = file_url(&path)?;
    config.setUrl(Some(&url));
    let archive = device
        .newBinaryArchiveWithDescriptor_error(&config)
        .map_err(|err| log::debug!("Unable to open Metal binary archive: {err:?}"))
        .ok()?;
    let loaded = pipeline(device, descriptor, &archive)?;
    log::debug!("Metal binary archive hit");
    Some(loaded)
}

pub(super) fn build(
    device: &ProtocolObject<dyn MTLDevice>,
    descriptor: &MTLComputePipelineDescriptor,
) -> Option<(Pipeline, Option<serde_bytes::ByteBuf>)> {
    let config = MTLBinaryArchiveDescriptor::new();
    let archive = device.newBinaryArchiveWithDescriptor_error(&config).ok()?;
    archive
        .addComputePipelineFunctionsWithDescriptor_error(descriptor)
        .ok()?;
    let compiled = pipeline(device, descriptor, &archive)?;
    // A successfully compiled pipeline remains usable if persisting it fails.
    let bytes = (|| {
        let temporary = tempfile::tempdir().ok()?;
        let path = temporary.path().join("pipeline.metallib");
        let url = file_url(&path)?;
        archive.serializeToURL_error(&url).ok()?;
        Some(serde_bytes::ByteBuf::from(std::fs::read(path).ok()?))
    })();
    Some((compiled, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCompileOptions, MTLLibrary};

    #[test]
    fn round_trip_and_invalid_archive() {
        let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device");
        let source = NSString::from_str(
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void identity(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]]) { out[id] = id; }",
        );
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&MTLCompileOptions::new()))
            .unwrap();
        let function = library
            .newFunctionWithName(&NSString::from_str("identity"))
            .unwrap();
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        descriptor.setSupportIndirectCommandBuffers(true);
        let (first, archive) = build(&device, &descriptor).expect("build archive");
        let archive = archive.expect("serialize archive");
        let loaded = load(&device, &descriptor, archive.as_ref()).expect("strict archive hit");
        assert_eq!(
            loaded.maxTotalThreadsPerThreadgroup(),
            first.maxTotalThreadsPerThreadgroup()
        );
        assert!(load(&device, &descriptor, b"not an archive").is_none());
        assert!(descriptor.binaryArchives().is_none());
    }
}
