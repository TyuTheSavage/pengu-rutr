const STAGING: Table = By::Slot.table(0x75E_75A0, 8, 7, Fill::Zero);
const VIEWPORT_POINTERS: Table = Table {
    len: 0x38,
    ..By::Slot.table(0x876_69C0, 8, 53, Fill::Zero)
};
const SEMAPHORE: Table = By::Thread.table(0x75D_EFC0, 8, 12, Fill::Zero);
const DIRTY: Table = Table {
    len: 0x48,
    rows: &[0x0, 0x18, 0x30],
    ..By::Slot.table(0x8FC_F880, 4, 3251, Fill::Copy)
};
const RESET_WORDS: Table = By::Worker.table(0x9C3_B770, 4, 9, Fill::Ones);

const TABLES: &[Table] = &[
    STAGING,
    Table {
        fix: &[0x8, 0x190],
        ..By::Slot.table(0x78A_9C00, 1280, 81, Fill::Copy)
    },
    By::Worker.table(0x84A_3600, 1840, 11, Fill::Zero),
    VIEWPORT_POINTERS,
    By::Worker.table(0x876_7770, 1840, 17, Fill::Zero),
    Table {
        len: 0xDA70,
        rows: &[0x0, 0x48D0, 0x91A0],
        ..By::Worker.table(0x877_03E0, 3728, 79, Fill::Copy)
    },
    By::Slot.table(0x8FE_F390, 13664, 13, Fill::Copy),
    By::Worker.table(0x689_1A10, 4, 4, Fill::Ones),
    Table {
        len: 0x58,
        rows: &[0x0, 0x1C, 0x38],
        ..By::Slot.table(0x75E_AC00, 4, 17, Fill::Copy)
    },
    Table {
        fields: &[(0x53_755E, 0x1E8), (0x4EA_6662, 0x1E8), (0x55B_C90D, 0x1E8)],
        ..By::Worker.table(0x84D_CBA8, 4, 5, Fill::Zero)
    },
    Table {
        extra: &[0x533_8D1A],
        ..By::Worker.table(0x9DD_8F38, 8, 0, Fill::Zero)
    },
    By::Slot.table(0x68B_6EA0, 4, 3, Fill::Copy),
    By::Worker.table(0x6B4_D702, 1, 3, Fill::Zero),
    SEMAPHORE,
    By::Worker.table(0x75E_ACC0, 4, 5, Fill::Zero),
    By::Worker.table(0x75E_ACE0, 4, 8, Fill::Zero),
    By::Slot.table(0x765_8960, 1, 3, Fill::Copy),
    Table {
        len: 0x12,
        rows: &[0x0, 0xC],
        ..By::Slot.table(0x77A_EBE8, 1, 11, Fill::Copy)
    },
    By::Worker.table(0x84A_1030, 1840, 8, Fill::Zero),
    By::Worker.table(0x84A_3420, 8, 3, Fill::Zero),
    By::Worker.table(0x852_83E0, 4, 2, Fill::Zero),
    By::Worker.table(0x852_8400, 8, 1, Fill::Zero),
    By::Worker.table(0x852_8430, 8, 2, Fill::Zero),
    By::Worker.table(0x852_8460, 16, 2, Fill::Zero),
    By::Worker.table(0x855_A520, 1840, 6, Fill::Zero),
    By::Worker.table(0x855_D060, 1840, 6, Fill::Zero),
    By::Worker.table(0x876_7740, 1, 3, Fill::Zero),
    By::Worker.table(0x876_7745, 1, 3, Fill::Zero),
    By::Worker.table(0x876_FEB0, 64, 3, Fill::Zero),
    By::Worker.table(0x876_FFF0, 16, 3, Fill::Zero),
    By::Worker.table(0x877_0040, 16, 25, Fill::Zero),
    By::Worker.table(0x87B_AA00, 72, 19, Fill::Zero),
    By::Slot.table(0x8FC_A220, 128, 96, Fill::Copy),
    By::Slot.table(0x8FC_A520, 68, 30, Fill::Copy),
    By::Slot.table(0x8FC_A6C0, 340, 28, Fill::Copy),
    By::Slot.table(0x8FC_AEC0, 2044, 132, Fill::Copy),
    By::Slot.table(0x8FC_DEB0, 656, 83, Fill::Copy),
    By::Slot.table(0x8FC_EE10, 12, 8, Fill::Copy),
    By::Slot.table(0x8FC_EE60, 288, 78, Fill::Copy),
    By::Slot.table(0x8FC_F520, 68, 16, Fill::Copy),
    DIRTY,
    By::Slot.table(0x8FC_F8D4, 1, 6, Fill::Copy),
    By::Slot.table(0x8FC_F8E0, 4, 12, Fill::Copy),
    By::Slot.table(0x8FC_F900, 4, 4, Fill::Copy),
    By::Slot.table(0x908_F660, 8, 6, Fill::Copy),
    By::Slot.table(0x908_F690, 8, 6, Fill::Copy),
    By::Worker.table(0x9C3_B750, 4, 4, Fill::Ones),
    RESET_WORDS,
    By::Worker.table(0xA94_2F20, 1, 17, Fill::Zero),
    By::Worker.table(0xA94_2F30, 16, 7, Fill::Zero),
    By::Thread.table(0x9C3_D670, 64, 5, Fill::Zero),
    By::Rank.table(0x9C3_D7F0, 4, 8, Fill::Zero),
    By::AsyncSlot.table(0x75D_F050, 8, 13, Fill::Ones),
    By::ContextId.table(0x75E_7EC0, 8, 2, Fill::Zero),
    By::ContextId.table(0x75E_7F20, 8, 2, Fill::Zero),
    By::ContextId.table(0x75E_8F34, 4, 5, Fill::Zero),
    By::ContextId.table(0x75E_8F80, 0x80, 5, Fill::Zero),
    By::ContextId.table(0x75E_9580, 0x1E0, 5, Fill::Zero),
    By::ContextId.table(0x766_3CF0, 0x288, 2, Fill::Zero),
    By::ContextId.table(0x918_8C70, 8, 3, Fill::Zero),
    By::ContextId.table(0x91A_C980, 8, 8, Fill::Zero),
    By::ContextId.table(0x9AB_3B80, 4, 92, Fill::Zero),
    By::ContextId.table(0x9AB_3BB0, 4, 81, Fill::Zero),
    By::ContextId.table(0x9AB_3BE0, 4, 80, Fill::Zero),
    By::ContextId.table(0x9AB_3C10, 8, 78, Fill::Zero),
];

const fn index_of(table: Table) -> usize {
    let mut i = 0;
    while i < TABLES.len() {
        if TABLES[i].rva == table.rva {
            return i;
        }
        i += 1;
    }
    panic!("missing recording table")
}

const STAGING_TABLE: usize = index_of(STAGING);
const VIEWPORT_POINTERS_TABLE: usize = index_of(VIEWPORT_POINTERS);
const SEMAPHORE_TABLE: usize = index_of(SEMAPHORE);
const DIRTY_TABLE: usize = index_of(DIRTY);
const RESET_TABLE: usize = index_of(RESET_WORDS);

const REPLAY: &[(usize, u32)] = &[
    (0x20_6EA0, 0x0),
    (0x20_9050, 0x800),
    (0x8C_BED0, 0x0),
    (0x8C_C5D0, 0x0),
    (0x97_8E60, 0x0),
    (0xA6_89C0, 0x0),
    (0xFF_0120, 0x410),
    (0x103_4A30, 0x0),
    (0x118_1470, 0x0),
    (0x118_18D0, 0x0),
    (0x15B_FC30, 0x0),
    (0x175_E380, 0x0),
    (0x204_FEC0, 0x0),
    (0x205_0590, 0x0),
    (0x205_3340, 0x0),
    (0x205_3670, 0x0),
    (0x205_3D20, 0x0),
    (0x205_43E0, 0x0),
    (0x205_4740, 0x0),
    (0x375_10C0, 0x0),
    (0x375_17B0, 0x0),
    (0x375_21B0, 0x0),
    (0x4E3_5520, 0x0),
    (0x4E5_5390, 0x0),
    (0x4E5_5600, 0x0),
    (0x4E5_5D80, 0x0),
    (0x4E5_65A0, 0x0),
    (0x4E5_7340, 0x0),
    (0x4E7_BD10, 0x0),
    (0x4E9_6E50, 0x0),
    (0x4EF_BE60, 0x0),
    (0x4F1_92A0, 0x100),
    (0x4F1_9610, 0x100),
    (0x4F1_99D0, 0x100),
    (0x4F1_9DC0, 0x100),
    (0x4F4_DC10, 0x0),
    (0x4FA_7AD0, 0x618),
    (0x4FA_8650, 0x0),
    (0x4FA_8840, 0x618),
    (0x500_4200, 0x800),
    (0x500_4850, 0x800),
    (0x500_4C30, 0x800),
    (0x500_50D0, 0x0),
    (0x500_5BC0, 0x800),
    (0x501_78C0, 0x0),
    (0x509_5490, 0x0),
    (0x509_5DE0, 0x0),
    (0x509_6530, 0x0),
    (0x50C_D410, 0x0),
    (0x50C_F790, 0x0),
    (0x50D_2200, 0x0),
    (0x50D_30E0, 0x0),
    (0x50D_3FC0, 0x0),
    (0x50D_4700, 0x0),
    (0x50D_4DC0, 0x0),
    (0x50D_54E0, 0x0),
    (0x50D_6C20, 0x0),
    (0x50D_75D0, 0x0),
    (0x51D_A8C0, 0x0),
    (0x51F_AB80, 0x0),
    (0x521_6120, 0x0),
    (0x521_68A0, 0x0),
    (0x525_C1F0, 0x0),
    (0x525_CB20, 0x0),
    (0x533_9BE0, 0x20),
    (0x533_9F90, 0x0),
    (0x533_A630, 0x0),
    (0x533_ADA0, 0x0),
    (0x533_B480, 0x0),
    (0x533_BB70, 0x0),
    (0x533_C260, 0x0),
    (0x533_C970, 0x0),
    (0x533_D270, 0x0),
    (0x533_DB70, 0x0),
    (0x533_E470, 0x0),
    (0x533_ED70, 0x0),
    (0x533_F4A0, 0x0),
    (0x533_FE70, 0x0),
    (0x534_0B70, 0x0),
    (0x534_1290, 0x0),
    (0x534_19F0, 0x0),
    (0x534_2B30, 0x0),
    (0x534_3C80, 0x0),
    (0x53B_3B70, 0x0),
    (0x53C_8630, 0x0),
    (0x53C_8F20, 0x0),
    (0x53C_B980, 0x0),
    (0x550_DC10, 0x0),
    (0x557_CD60, 0x0),
    (0x557_D730, 0x0),
    (0x557_DE80, 0x0),
    (0x557_E540, 0x0),
    (0x557_EC50, 0x0),
    (0x557_F310, 0x0),
    (0x557_F9D0, 0x0),
    (0x558_0080, 0x0),
    (0x558_0730, 0x0),
    (0x558_0DE0, 0x0),
    (0x558_1630, 0x0),
    (0x558_1DC0, 0x0),
];

const PARTICLE_USES: &[(usize, usize)] = &[
    (0xC_530A, 0),
    (0x4DE_565F, 0),
    (0x4F5_DD35, 0),
    (0xC_5335, 1),
    (0x4A_A60D, 1),
    (0x4A_A666, 1),
    (0x4A_A698, 1),
    (0x4F5_DD60, 1),
    (0x533_8C0E, 2),
];
