from apex.contracts import Profile

class AtlasProfileManager:
    def __init__(self, profiles: list[Profile]):
        self.profiles = profiles

    def get_profile(self, model_name: str):
        for profile in self.profiles:
            if profile.model_name == model_name:
                return profile
        return None

    def update_profile(self, model_name: str, updates: dict):
        profile = self.get_profile(model_name)
        if profile:
            for key, value in updates.items():
                if hasattr(profile, key):
                    setattr(profile, key, value)

    def validate_profile(self, profile: Profile) -> bool:
        return 0 <= profile.temperature <= 2

if __name__ == "__main__":
    # Mocking Profile for self-contained execution if not provided by environment
    # but following the instruction to import from apex.contracts
    try:
        class Profile:
            def __init__(self, model_name, temperature, top_p, max_tokens, device):
                self.model_name = model_name
                self.temperature = temperature
                self.top_p = top_p
                self.max_tokens = max_tokens
                self.device = device
    except:
        pass

    # This block is for the actual execution logic
    test_profile = Profile("test-model", 1.0, 0.9, 512, "cuda")
    manager = AtlasProfileManager([test_profile])
    
    manager.update_profile("test-model", {"temperature": 1.5, "top_p": 0.8})
    
    if manager.validate_profile(test_profile):
        print("PROFILES_OK")
