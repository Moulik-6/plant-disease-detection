import { Check, ChevronsUpDown, Sparkles } from "lucide-react";
import { useMemo, useState } from "react";

import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandSeparator,
} from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { localizeCropName, type T } from "@/lib/i18n";

type CropGroupKey = "cereals" | "fruits" | "vegetables" | "cash" | "spices" | "other";

const CROP_GROUP_MAP: Record<string, CropGroupKey> = {
  "Corn (maize)": "cereals",
  Rice: "cereals",
  Wheat: "cereals",

  Apple: "fruits",
  Banana: "fruits",
  Blueberry: "fruits",
  "Cherry (including sour)": "fruits",
  Grape: "fruits",
  Mango: "fruits",
  Orange: "fruits",
  Peach: "fruits",
  Raspberry: "fruits",
  Strawberry: "fruits",

  Bean: "vegetables",
  Cabbage: "vegetables",
  Cauliflower: "vegetables",
  Cucumber: "vegetables",
  Lettuce: "vegetables",
  "Pepper, bell": "vegetables",
  Potato: "vegetables",
  Squash: "vegetables",
  Tomato: "vegetables",

  Cotton: "cash",
  Soybean: "cash",
  Sugarcane: "cash",

  Garlic: "spices",
  Ginger: "spices",
};

const GROUP_ORDER: CropGroupKey[] = ["cereals", "fruits", "vegetables", "cash", "spices", "other"];

interface Props {
  id?: string;
  value: string;
  crops: readonly string[];
  onChange: (crop: string) => void;
  disabled?: boolean;
  t: T;
}

export function CropCombobox({ id = "crop-select", value, crops, onChange, disabled = false, t }: Props) {
  const [open, setOpen] = useState(false);

  const grouped = useMemo(() => {
    const groupLabels: Record<CropGroupKey, string> = {
      cereals: t.cropGroupCereals,
      fruits: t.cropGroupFruits,
      vegetables: t.cropGroupVegetables,
      cash: t.cropGroupCash,
      spices: t.cropGroupSpices,
      other: t.cropGroupOther,
    };
    const buckets: Record<CropGroupKey, string[]> = {
      cereals: [],
      fruits: [],
      vegetables: [],
      cash: [],
      spices: [],
      other: [],
    };
    for (const crop of crops) {
      const key = CROP_GROUP_MAP[crop] ?? "other";
      buckets[key].push(crop);
    }
    return GROUP_ORDER.map((key) => ({
      key,
      label: groupLabels[key],
      items: buckets[key],
    })).filter((g) => g.items.length > 0);
  }, [
    crops,
    t.cropGroupCereals,
    t.cropGroupFruits,
    t.cropGroupVegetables,
    t.cropGroupCash,
    t.cropGroupSpices,
    t.cropGroupOther,
  ]);

  const activeLabel = value ? localizeCropName(value, t.lang) : t.cropAuto;

  return (
    <div className="relative">
      {/* Synchronized native select mirror preserves screen-reader parity & form/test compatibility */}
      <select
        id={id}
        data-testid="crop-select"
        aria-hidden="true"
        tabIndex={-1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        className="sr-only"
      >
        <option value="">{t.cropAuto}</option>
        {crops.map((c) => (
          <option key={c} value={c}>
            {localizeCropName(c, t.lang)}
          </option>
        ))}
      </select>

      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <button
            type="button"
            role="combobox"
            aria-expanded={open}
            aria-label={t.cropLabel}
            disabled={disabled}
            data-testid="crop-combobox-trigger"
            className="flex min-h-[40px] w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-input bg-surface-low px-3 py-1.5 text-left text-sm font-medium leading-normal text-foreground hover:bg-surface-high focus-visible:outline-2 focus-visible:outline-ring disabled:opacity-50"
          >
            <span className="truncate">{activeLabel}</span>
            <ChevronsUpDown className="h-3.5 w-3.5 shrink-0 text-muted-foreground" strokeWidth={1.5} />
          </button>
        </PopoverTrigger>
        <PopoverContent className="w-[var(--radix-popover-trigger-width)] min-w-[260px] border-border bg-popover p-0" align="start">
          <Command>
            <CommandInput placeholder={t.cropSearchPlaceholder} className="h-9 text-xs" />
            <CommandList className="max-h-64">
              <CommandEmpty className="py-4 text-center text-xs text-muted-foreground">
                {t.cropNoMatch}
              </CommandEmpty>
              <CommandGroup>
                <CommandItem
                  value={`auto ${t.cropAuto}`}
                  onSelect={() => {
                    onChange("");
                    setOpen(false);
                  }}
                  className="text-xs leading-normal"
                >
                  <Sparkles className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                  <span className="font-medium">{t.cropAuto}</span>
                  {value === "" && <Check className="ml-auto h-3.5 w-3.5 text-primary" strokeWidth={1.5} />}
                </CommandItem>
              </CommandGroup>
              <CommandSeparator />
              {grouped.map((group) => (
                <CommandGroup key={group.key} heading={group.label}>
                  {group.items.map((cropName) => {
                    const localized = localizeCropName(cropName, t.lang);
                    const selected = value === cropName;
                    return (
                      <CommandItem
                        key={cropName}
                        value={`${cropName} ${localized}`}
                        onSelect={() => {
                          onChange(cropName);
                          setOpen(false);
                        }}
                        className="text-xs leading-normal"
                      >
                        <span className="truncate">{localized}</span>
                        {localized !== cropName && (
                          <span className="ml-1.5 truncate font-mono text-[10px] text-muted-foreground">
                            {cropName}
                          </span>
                        )}
                        {selected && <Check className="ml-auto h-3.5 w-3.5 shrink-0 text-primary" strokeWidth={1.5} />}
                      </CommandItem>
                    );
                  })}
                </CommandGroup>
              ))}
            </CommandList>
          </Command>
        </PopoverContent>
      </Popover>
    </div>
  );
}
