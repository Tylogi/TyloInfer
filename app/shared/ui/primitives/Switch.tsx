import '../styles/primitives.css';

interface SwitchProps {
  checked: boolean;

  onCheckedChange: (checked: boolean) => void;
  label: string;
  disabled?: boolean;
  id?: string;
}

export function Switch({ checked, onCheckedChange, label, disabled, id }: SwitchProps) {
  return (
    <button
      id={id}
      className="studio-switch"
      type="button"
      role="switch"
      aria-label={label}
      aria-checked={checked}
      data-state={checked ? 'checked' : 'unchecked'}
      disabled={disabled}
      onClick={() => {
        onCheckedChange(!checked);
      }}
    >
      <span className="studio-switch-thumb" data-state={checked ? 'checked' : 'unchecked'} />
    </button>
  );
}
