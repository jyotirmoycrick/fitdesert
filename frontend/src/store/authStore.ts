import { create } from 'zustand';
import * as SecureStore from 'expo-secure-store';
import axios from 'axios';

interface User {
  id: string;
  email: string;
  name: string;
  role: 'gym_manager' | 'trainee' | 'trainer' | 'head_admin';
  picture?: string;
}

interface AuthState {
  user: User | null;
  sessionToken: string | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  setUser: (user: User | null) => void;
  setSessionToken: (token: string | null) => Promise<void>;
  logout: () => Promise<void>;
  initialize: () => Promise<void>;
}

export const useAuthStore = create<AuthState>((set) => ({
  user: null,
  sessionToken: null,
  isAuthenticated: false,
  isLoading: true,

  setUser: (user) => set({ user, isAuthenticated: !!user }),

  setSessionToken: async (token) => {
    if (token) {
      await SecureStore.setItemAsync('session_token', token);
    } else {
      await SecureStore.deleteItemAsync('session_token');
    }
    set({ sessionToken: token, isAuthenticated: !!token });
  },

  logout: async () => {
    await SecureStore.deleteItemAsync('session_token');
    set({ user: null, sessionToken: null, isAuthenticated: false });
  },

  initialize: async () => {
    try {
      const token = await SecureStore.getItemAsync('session_token');
      if (!token) {
        set({ isLoading: false });
        return;
      }

      // 🔥 Fetch user data using stored token
      const res = await axios.get(`${process.env.EXPO_PUBLIC_BACKEND_URL}/api/auth/me`, {
        headers: { Authorization: `Bearer ${token}` },
      });

      set({
        sessionToken: token,
        user: res.data,
        isAuthenticated: true,
        isLoading: false,
      });
    } catch (error) {
      console.error('Failed to reauthenticate:', error);
      await SecureStore.deleteItemAsync('session_token');
      set({ user: null, sessionToken: null, isAuthenticated: false, isLoading: false });
    }
  },
}));
