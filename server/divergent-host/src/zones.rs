//! The system's time zone database, for each system the host runs on by itself. On Android only the app can ask for it
//! ([`super::services::Device`]).

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod system {
    use objc2_foundation::{NSDate, NSString, NSTimeZone};

    pub fn offset_seconds(zone: &str, epoch_ms: f64) -> Option<i64> {
        let tz = if zone.is_empty() {
            NSTimeZone::localTimeZone()
        } else {
            NSTimeZone::timeZoneWithName(&NSString::from_str(zone))?
        };
        let date = NSDate::dateWithTimeIntervalSince1970(epoch_ms / 1000.0);
        Some(tz.secondsFromGMTForDate(&date) as i64)
    }

    pub fn local() -> Option<String> {
        Some(NSTimeZone::localTimeZone().name().to_string())
    }
}

/// `/usr/share/zoneinfo`, and `/etc/localtime` for the machine's own.
#[cfg(target_os = "linux")]
mod system {
    use jiff::Timestamp;
    use jiff::tz::TimeZone;

    pub fn offset_seconds(zone: &str, epoch_ms: f64) -> Option<i64> {
        let tz = if zone.is_empty() { TimeZone::system() } else { TimeZone::get(zone).ok()? };
        let at = Timestamp::from_millisecond(epoch_ms as i64).ok()?;
        Some(i64::from(tz.to_offset(at).seconds()))
    }

    pub fn local() -> Option<String> {
        TimeZone::system().iana_name().map(str::to_owned)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
mod system {
    pub fn offset_seconds(_zone: &str, _epoch_ms: f64) -> Option<i64> {
        None
    }
    pub fn local() -> Option<String> {
        None
    }
}

pub use system::{local, offset_seconds};

#[cfg(all(test, any(target_os = "macos", target_os = "ios", target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn a_zones_offset_follows_its_clock_changes() {
        // 2026-01-15 and 2026-07-15, noon UTC.
        let (winter, summer) = (1_768_478_400_000.0, 1_784_116_800_000.0);
        assert_eq!(offset_seconds("Europe/Berlin", winter), Some(3600));
        assert_eq!(offset_seconds("Europe/Berlin", summer), Some(7200));
        assert_eq!(offset_seconds("Asia/Kolkata", summer), Some(19_800));
        assert_eq!(offset_seconds("America/St_Johns", winter), Some(-12_600));
        // Past the years a zone's file lists, its rule goes on: 2060-07-15.
        assert_eq!(offset_seconds("Europe/Berlin", 2_857_032_000_000.0), Some(7200));
        assert_eq!(offset_seconds("Mars/Olympus", winter), None);
        assert!(offset_seconds("", winter).is_some());
    }
}
