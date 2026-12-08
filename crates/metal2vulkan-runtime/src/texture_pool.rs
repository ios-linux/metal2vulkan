//! Bounded reuse pool for retired plain/managed 2D `VkImage`s (`Private`, `Shared`, `Managed`)
//! and their default `VkImageView`s.
//!
//! Only plain/managed, single-sample, non-array 2D textures backed by runtime memory
//! ([`Backing::Placed`] or non-spilled [`Backing::Own`]) enter the pool (any independent shadow
//! image owned by `Image::shadowing` retires via `Free::Shadow`), and only in
//! [`crate::reaper::free`] once every command buffer and upload that named them has retired and
//! set 1 has been vacated.
//! Reused handles always receive a fresh `Arc<Image>` with `homed = false`, `first = UNDEFINED`,
//! and `zero = Some(...)`, so read-before-write textures stay zero-initialized while full-extent
//! `LoadAction::Clear` / `DontCare` render targets still skip homing. Sticky `feedback_hint` is
//! carried through the pool so recycled feedback render targets avoid repeat rendering interrupts.

use crate::device::{lock, Core};
use crate::reaper::Free;
use crate::texture::{Backing, DerivedViewKey, TextureDescriptor};
use crate::{PixelFormat, StorageMode, TextureSwizzleChannels, TextureType, TextureUsage};
use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

/// Maximum allocation size of a single pooled texture (16 MiB).
pub(crate) const MAX_ENTRY_BYTES: u64 = 16 << 20;

/// Maximum number of idle textures kept in the pool at once.
const MAX_ENTRIES: usize = 256;

/// Idle age before a pooled texture is evicted back to its texture block (30 seconds, covering
/// periodic modal/sheet/keyboard overlay lifecycles at 2x without thrashing VkImage/VkImageView creation).
const IDLE_AGE_NANOS: u64 = 30_000_000_000;

/// Exact lookup key for a pooled 2D texture and its default sampled/storage views.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TexturePoolKey {
    pub(crate) pixel_format: PixelFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) mipmap_level_count: u32,
    pub(crate) usage: TextureUsage,
    pub(crate) swizzle: TextureSwizzleChannels,
}

impl TexturePoolKey {
    /// Returns a key when `d` is eligible for 2D texture pooling (`Private`, `Shared`, or
    /// `Managed` — all three use identical `Bind::Pooled` `VkImage`s and views).
    pub(crate) fn of(d: &TextureDescriptor, usage: TextureUsage) -> Option<Self> {
        if !matches!(
            d.storage_mode,
            StorageMode::Private | StorageMode::Shared | StorageMode::Managed
        ) || d.texture_type != TextureType::Type2D
            || d.depth != 1
            || d.array_length != 1
            || d.sample_count != 1
        {
            return None;
        }
        Some(Self {
            pixel_format: d.pixel_format,
            width: d.width,
            height: d.height,
            mipmap_level_count: d.mipmap_level_count,
            usage,
            swizzle: d.swizzle,
        })
    }
}

/// Retired raw Vulkan image, backing place, and default + derived views awaiting reuse or destruction.
pub(crate) struct PooledTexture {
    pub(crate) key: TexturePoolKey,
    pub(crate) image: vk::Image,
    pub(crate) backing: Backing,
    pub(crate) bytes: u64,
    pub(crate) views: [Option<vk::ImageView>; 2],
    pub(crate) derived_views: Vec<(DerivedViewKey, vk::ImageView)>,
    pub(crate) sampled_is_attachment: bool,
    pub(crate) feedback_hint: bool,
    parked_at: u64,
}

impl PooledTexture {
    /// Packages retired raw handles for deferred pooling via [`Free::RecyclableTexture`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        key: TexturePoolKey,
        image: vk::Image,
        backing: Backing,
        bytes: u64,
        views: [Option<vk::ImageView>; 2],
        derived_views: Vec<(DerivedViewKey, vk::ImageView)>,
        sampled_is_attachment: bool,
        feedback_hint: bool,
    ) -> Self {
        Self {
            key,
            image,
            backing,
            bytes,
            views,
            derived_views,
            sampled_is_attachment,
            feedback_hint,
            parked_at: 0,
        }
    }

    /// Converts a pooled entry into the `Objects` tuple expected by texture creation.
    pub(crate) fn into_objects(
        self,
    ) -> (
        vk::Image,
        Backing,
        u64,
        Option<vk::ImageView>,
        Option<vk::ImageView>,
        bool,
    ) {
        (
            self.image,
            self.backing,
            self.bytes,
            self.views[0],
            self.views[1],
            self.sampled_is_attachment,
        )
    }

    /// Converts an evicted or drained entry into a `Free::PooledTexture` (does not adjust
    /// `Gauge::Textures`, which already fell when the texture retired into the pool).
    pub(crate) fn into_free(self) -> Free {
        Free::PooledTexture {
            views: self.views,
            derived_views: self.derived_views.into_iter().map(|(_, v)| v).collect(),
            image: self.image,
            backing: self.backing,
        }
    }
}

struct Entry {
    seq: u64,
    tex: PooledTexture,
}

struct PoolState {
    buckets: HashMap<TexturePoolKey, Vec<Entry>>,
    order: VecDeque<(u64, TexturePoolKey)>,
    bytes: u64,
    count: usize,
    next_seq: u64,
    closed: bool,
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    hits: u64,
}

/// Device-owned bounded pool of idle Private 2D textures.
pub(crate) struct TexturePool {
    cap_bytes: u64,
    state: Mutex<PoolState>,
}

impl TexturePool {
    /// Creates a pool bounded to `cap_bytes` (`0` disables pooling with zero locking overhead).
    pub(crate) fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes,
            state: Mutex::new(PoolState {
                buckets: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
                count: 0,
                next_seq: 0,
                closed: false,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                hits: 0,
            }),
        }
    }

    /// Whether pooling is enabled on this device.
    pub(crate) fn enabled(&self) -> bool {
        self.cap_bytes > 0
    }

    /// Pops the most recently retired entry matching `key` (LIFO), if any.
    pub(crate) fn take(&self, key: TexturePoolKey) -> Option<PooledTexture> {
        if self.cap_bytes == 0 {
            return None;
        }
        let mut state = lock(&self.state);
        let entry = {
            let bucket = state.buckets.get_mut(&key)?;
            let popped = bucket.pop()?;
            if bucket.is_empty() {
                state.buckets.remove(&key);
            }
            popped
        };
        state.bytes -= entry.tex.bytes;
        state.count -= 1;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            state.hits += 1;
        }
        Some(entry.tex)
    }

    /// Inserts a retired texture into the pool at `now`, returning `(became_nonempty, evicted)`
    /// where `evicted` contains any entries that must be destroyed outside the pool lock.
    pub(crate) fn put_at(
        &self,
        mut entry: PooledTexture,
        now: u64,
    ) -> (bool, Vec<PooledTexture>) {
        if self.cap_bytes == 0 || entry.bytes > self.cap_bytes || entry.bytes > MAX_ENTRY_BYTES {
            return (false, vec![entry]);
        }
        let mut state = lock(&self.state);
        if state.closed {
            return (false, vec![entry]);
        }
        let was_empty = state.count == 0;
        let mut evicted = Vec::new();
        while state.bytes.saturating_add(entry.bytes) > self.cap_bytes
            || state.count >= MAX_ENTRIES
        {
            match Self::pop_oldest(&mut state) {
                Some(old) => evicted.push(old),
                None => break,
            }
        }
        if state.bytes.saturating_add(entry.bytes) > self.cap_bytes || state.count >= MAX_ENTRIES {
            evicted.push(entry);
            return (false, evicted);
        }
        entry.parked_at = now;
        let seq = state.next_seq;
        state.next_seq = seq.wrapping_add(1);
        let key = entry.key;
        state.bytes += entry.bytes;
        state.count += 1;
        state.buckets.entry(key).or_default().push(Entry { seq, tex: entry });
        state.order.push_back((seq, key));
        (was_empty, evicted)
    }

    /// Inserts a retired texture stamped with the current host time.
    pub(crate) fn put(&self, entry: PooledTexture) -> (bool, Vec<PooledTexture>) {
        self.put_at(entry, crate::host_time())
    }

    /// Returns the oldest entry whose idle age reached [`IDLE_AGE_NANOS`] (`Some(Ok(tex))`), the
    /// next host time an entry becomes due (`Some(Err(at))`), or `None` when the pool is empty.
    pub(crate) fn due(&self, now: u64) -> Option<Result<PooledTexture, u64>> {
        if self.cap_bytes == 0 {
            return None;
        }
        let mut state = lock(&self.state);
        loop {
            let &(seq, key) = state.order.front()?;
            let parked_at = state
                .buckets
                .get(&key)
                .and_then(|bucket| bucket.iter().find(|e| e.seq == seq))
                .map(|e| e.tex.parked_at);
            let Some(parked_at) = parked_at else {
                state.order.pop_front();
                continue;
            };
            let at = parked_at.saturating_add(IDLE_AGE_NANOS);
            if now < at {
                return Some(Err(at));
            }
            state.order.pop_front();
            let tex = Self::remove_entry(&mut state, key, seq)?;
            return Some(Ok(tex));
        }
    }

    /// Empties the pool and destroys every pooled texture immediately. When `close` is `true`
    /// (device teardown), subsequent inserts are rejected and destroyed directly.
    pub(crate) fn drain(&self, core: &Core, close: bool) -> usize {
        let drained = {
            let mut state = lock(&self.state);
            if close {
                state.closed = true;
            }
            if state.count == 0 {
                return 0;
            }
            let mut out = Vec::with_capacity(state.count);
            for (_, bucket) in state.buckets.drain() {
                for entry in bucket {
                    out.push(entry.tex);
                }
            }
            state.order.clear();
            state.bytes = 0;
            state.count = 0;
            out
        };
        let count = drained.len();
        for tex in drained {
            crate::reaper::free(core, tex.into_free());
        }
        count
    }

    /// Removes and returns the oldest live entry in FIFO insertion order.
    fn pop_oldest(state: &mut PoolState) -> Option<PooledTexture> {
        while let Some((seq, key)) = state.order.pop_front() {
            if let Some(tex) = Self::remove_entry(state, key, seq) {
                return Some(tex);
            }
        }
        None
    }

    /// Removes the entry with `(key, seq)` from `state.buckets` and updates accounting.
    fn remove_entry(state: &mut PoolState, key: TexturePoolKey, seq: u64) -> Option<PooledTexture> {
        let bucket = state.buckets.get_mut(&key)?;
        let pos = bucket.iter().position(|e| e.seq == seq)?;
        let entry = bucket.remove(pos);
        if bucket.is_empty() {
            state.buckets.remove(&key);
        }
        state.bytes -= entry.tex.bytes;
        state.count -= 1;
        Some(entry.tex)
    }

    /// For the device tests: total pool hits recorded on this device.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hits(&self) -> u64 {
        lock(&self.state).hits
    }

    /// For the device tests: number of entries currently parked in the pool.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn len(&self) -> usize {
        lock(&self.state).count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn key(width: u32, height: u32) -> TexturePoolKey {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, width, height);
        d.storage_mode = StorageMode::Private;
        TexturePoolKey::of(&d, TextureUsage::SHADER_READ).expect("eligible key")
    }

    fn entry(key: TexturePoolKey, id: u64, bytes: u64) -> PooledTexture {
        PooledTexture::new(
            key,
            vk::Image::from_raw(id),
            Backing::InBlock,
            bytes,
            [Some(vk::ImageView::from_raw(id + 1000)), None],
            Vec::new(),
            true,
            true,
        )
    }

    #[test]
    fn lifo_reuse_and_cap_eviction() {
        let pool = TexturePool::new(2048);
        let k1 = key(16, 16);
        let k2 = key(32, 32);

        let (woke1, ev1) = pool.put_at(entry(k1, 1, 1024), 100);
        assert!(woke1 && ev1.is_empty());
        let (woke2, ev2) = pool.put_at(entry(k1, 2, 1024), 200);
        assert!(!woke2 && ev2.is_empty());

        // Inserting k2 exceeds 2048 cap -> evicts oldest (id=1) first.
        let (woke3, ev3) = pool.put_at(entry(k2, 3, 1024), 300);
        assert!(!woke3 && ev3.len() == 1);
        assert_eq!(ev3[0].image.as_raw(), 1);

        // LIFO take for k1 gets id=2 and preserves feedback_hint; second take is None.
        let hit = pool.take(k1).expect("hit");
        assert_eq!(hit.image.as_raw(), 2);
        assert!(hit.feedback_hint);
        assert!(pool.take(k1).is_none());

        // Due check respects 2s idle age for remaining entry id=3 (parked_at=300).
        assert!(matches!(pool.due(300 + IDLE_AGE_NANOS - 1), Some(Err(at)) if at == 300 + IDLE_AGE_NANOS));
        let due = pool.due(300 + IDLE_AGE_NANOS).expect("entry due").expect("ready");
        assert_eq!(due.image.as_raw(), 3);
        assert!(pool.due(300 + IDLE_AGE_NANOS).is_none());
    }

    #[test]
    fn disabled_or_ineligible_descriptors_bypass_pool() {
        let disabled = TexturePool::new(0);
        assert!(!disabled.enabled());
        let k = key(8, 8);
        let (woke, ev) = disabled.put_at(entry(k, 7, 256), 10);
        assert!(!woke && ev.len() == 1 && ev[0].image.as_raw() == 7);
        assert!(disabled.take(k).is_none());

        // Shared and Managed share the exact same Bind::Pooled key as Private.
        let mut shared = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
        shared.storage_mode = StorageMode::Shared;
        assert_eq!(TexturePoolKey::of(&shared, TextureUsage::SHADER_READ), Some(k));

        let mut managed = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
        managed.storage_mode = StorageMode::Managed;
        assert_eq!(TexturePoolKey::of(&managed, TextureUsage::SHADER_READ), Some(k));

        let mut memoryless = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
        memoryless.storage_mode = StorageMode::Memoryless;
        assert!(TexturePoolKey::of(&memoryless, TextureUsage::SHADER_READ).is_none());

        let mut array = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
        array.storage_mode = StorageMode::Private;
        array.array_length = 2;
        assert!(TexturePoolKey::of(&array, TextureUsage::SHADER_READ).is_none());
    }
}
